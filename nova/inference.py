import os
import gc
import sys
import math
import time
import random
import hashlib
import warnings
import argparse
import itertools
import subprocess
import re
from typing import Optional, List, Tuple, Any

from .layers import NovaLM, FastCausalAttention, cuda_autocast

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint

warnings.filterwarnings("ignore", message=".*torch.jit.script.*")

try:
    from datasets import load_dataset
    from tokenizers import Tokenizer, models, trainers, pre_tokenizers, decoders
except ImportError:
    print("[오류] 먼저 아래 명령으로 라이브러리를 설치해 주세요:")
    print("  pip install datasets tokenizers")
    sys.exit(1)

from .config import (
    PROJECT_ROOT,
    PROJECT_NAME,
    MODEL_NAME,
    VOCAB_SIZE,
    D_MODEL,
    N_LAYERS,
    ATTN_HEADS,
    SCATTER_DIM,
    SCATTER_HEADS,
    ATTN_EVERY,
    FFN_HIDDEN,
    CAVITY_BOUNCES,
    SEQ_LEN,
    BATCH_SIZE,
    GRAD_ACCUM_STEPS,
    LR,
    DEFAULT_STEPS,
    MAX_SAMPLES,
    DEFAULT_SYS,
    CKPT_PATH,
    PRETRAIN_CKPT_PATH,
    SFT_CKPT_PATH,
    TOK_PATH,
    CACHE_PATH,
    PRETRAIN_CACHE_PATH,
    DATASET_CACHE_DIR,
    PRETRAIN_PROMPTS,
    SFT_PROMPTS,
)


# ---------------------------------------------------------------------
# 0. 호환 유틸
# ---------------------------------------------------------------------
class _CompatRMSNorm(nn.Module):
    def __init__(self, dim: int, eps: float = 1e-6):
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim))

def generate_reply(
    model: NovaLM,
    tok: Tokenizer,
    state: Any,
    user_text: str,
    device: torch.device,
    amp_dtype: torch.dtype,
    temperature: float = 0.6,
    top_p: float = 0.9,
    max_new_tokens: int = 220,
    repetition_penalty: float = 1.12,
    repetition_window: int = 96,
    frequency_penalty: float = 0.06,
    min_new_tokens: int = 8,
    stream_print: bool = True,
    prompt_mode: str = "sft",
):
    usr_id = tok.token_to_id("<|user|>")
    ast_id = tok.token_to_id("<|assistant|>")
    end_id = tok.token_to_id("<|end|>")
    pad_id = tok.token_to_id("<|pad|>")
    sys_id = tok.token_to_id("<|system|>")
    unk_id = tok.token_to_id("<|unk|>")

    if prompt_mode == "pretrain":
        prompt_ids = tok.encode(user_text).ids
    elif prompt_mode == "sft":
        prompt_ids = [usr_id] + tok.encode(user_text).ids + [end_id, ast_id]
    else:
        raise ValueError(f"지원하지 않는 prompt_mode: {prompt_mode}")
    if not prompt_ids:
        raise ValueError("생성 프롬프트가 비어 있습니다.")
    inp = torch.tensor([prompt_ids], dtype=torch.long, device=device)

    with cuda_autocast(enabled=(device.type == "cuda"), dtype=amp_dtype):
        logits, state = model(inp, state=state)

    next_logits = logits[:, -1, :].float()
    gen_ids: List[int] = []
    printed_len = 0

    for _ in range(max_new_tokens):
        for sp in (pad_id, sys_id, usr_id, ast_id, unk_id):
            next_logits[:, sp] = float("-inf")

        # 작은 모델에서 특히 심한 자기반복을 가볍게 억제한다.
        # 전체 문맥이 아니라 최근 토큰만 보므로 캐시 속도에는 영향이 작다.
        recent = gen_ids[-repetition_window:]
        if recent:
            seen = torch.tensor(recent, device=device, dtype=torch.long)
            seen_logits = next_logits[:, seen]
            next_logits[:, seen] = torch.where(
                seen_logits > 0,
                seen_logits / repetition_penalty,
                seen_logits * repetition_penalty,
            )
            counts = torch.bincount(seen, minlength=next_logits.size(-1)).to(next_logits.dtype)
            next_logits -= frequency_penalty * counts.unsqueeze(0)
        if len(gen_ids) < min_new_tokens:
            next_logits[:, end_id] = float("-inf")

        if temperature <= 0.05:
            next_id = int(torch.argmax(next_logits, dim=-1).item())
        else:
            probs = F.softmax(next_logits / temperature, dim=-1)
            sorted_probs, sorted_idx = torch.sort(probs, descending=True)
            cum_probs = torch.cumsum(sorted_probs, dim=-1)
            mask = (cum_probs - sorted_probs) > top_p
            sorted_probs[mask] = 0.0
            sorted_probs = sorted_probs / sorted_probs.sum(dim=-1, keepdim=True)
            sampled = torch.multinomial(sorted_probs, num_samples=1)
            next_id = int(sorted_idx.gather(-1, sampled).item())

        tok_t = torch.tensor([[next_id]], dtype=torch.long, device=device)
        with cuda_autocast(enabled=(device.type == "cuda"), dtype=amp_dtype):
            logits, state = model(tok_t, state=state)
        next_logits = logits[:, -1, :].float()

        if next_id == end_id:
            break

        gen_ids.append(next_id)
        if stream_print:
            decoded = tok.decode(gen_ids, skip_special_tokens=True)
            safe = decoded[:-1] if decoded.endswith("\ufffd") else decoded
            if len(safe) > printed_len:
                print(safe[printed_len:], end="", flush=True)
                printed_len = len(safe)

    full_decoded = tok.decode(gen_ids, skip_special_tokens=True)
    if stream_print and len(full_decoded) > printed_len:
        print(full_decoded[printed_len:], end="", flush=True)
    return full_decoded, state


def clone_state(state: Tuple[List[Any], int]) -> Tuple[List[Any], int]:
    layer_states, pos = state
    cloned = []
    for st in layer_states:
        if isinstance(st, tuple):
            cloned.append((st[0].clone(), st[1].clone()))
        elif isinstance(st, torch.Tensor):
            cloned.append(st.clone())
        else:
            cloned.append(st)
    return cloned, pos


@torch.inference_mode()
def chat_loop(model: NovaLM, tok: Tokenizer, device: torch.device, amp_dtype: torch.dtype, temperature: float):
    model.eval()
    sys_id = tok.token_to_id("<|system|>")
    end_id = tok.token_to_id("<|end|>")
    current_sys = DEFAULT_SYS

    def build_sys(p: str):
        ids = [sys_id] + tok.encode(p).ids + [end_id]
        with cuda_autocast(enabled=(device.type == "cuda"), dtype=amp_dtype):
            init_states = []
            dt_c = amp_dtype if device.type == "cuda" else torch.float32
            for blk in model.blocks:
                if isinstance(blk.mixer, FastCausalAttention):
                    init_states.append((
                        torch.zeros(1, ATTN_HEADS, 0, D_MODEL // ATTN_HEADS, device=device, dtype=dt_c),
                        torch.zeros(1, ATTN_HEADS, 0, D_MODEL // ATTN_HEADS, device=device, dtype=dt_c),
                    ))
                else:
                    init_states.append(None)
            _, st = model(torch.tensor([ids], dtype=torch.long, device=device), state=(init_states, 0))
        return st

    sys_state = build_sys(current_sys)
    state = clone_state(sys_state)
    turn = 0

    print("\n" + "=" * 64)
    print("  NOVA-LM 50M 실시간 대화 모드 (max_len=512)")
    print("  명령어: /reset | /system <문구> | /temp <값> | /stats | /quit")
    print("=" * 64)

    while True:
        try:
            user_text = input("\n나 > ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\n종료합니다.")
            break
        if not user_text:
            continue
        if user_text in ("/quit", "/exit"):
            break
        if user_text == "/reset":
            state = clone_state(sys_state)
            turn = 0
            print("[시스템] 대화가 초기화되었습니다.")
            continue
        if user_text.startswith("/system "):
            current_sys = user_text[len("/system "):].strip()
            sys_state = build_sys(current_sys)
            state = clone_state(sys_state)
            turn = 0
            print(f"[시스템] 새 페르소나 적용: {current_sys}")
            continue
        if user_text.startswith("/temp "):
            try:
                temperature = max(0.0, float(user_text.split()[1]))
                print(f"[시스템] temperature = {temperature}")
            except Exception:
                print("[시스템] 사용법: /temp 0.6")
            continue
        if user_text == "/stats":
            norms = [f"{st.norm().item():.2f}" for st in state[0] if isinstance(st, torch.Tensor)]
            print(f"[상태] 누적 턴: {turn} | 누적 토큰: {state[1]} | NOVA 산란 ||M||: [{', '.join(norms)}]")
            continue

        print("NOVA > ", end="", flush=True)
        _, state = generate_reply(model, tok, state, user_text, device, amp_dtype, temperature=temperature)
        print()
        turn += 1


