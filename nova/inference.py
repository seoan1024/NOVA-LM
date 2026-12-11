import sys
from typing import List, Tuple, Any

import torch
import torch.nn.functional as F

from .layers import NovaLM, FastCausalAttention, cuda_autocast

try:
    from tokenizers import Tokenizer
except ImportError:
    print("[오류] 먼저 아래 명령으로 라이브러리를 설치해 주세요:")
    print("  pip install datasets tokenizers")
    sys.exit(1)

from .config import (
    ATTN_HEADS,
    D_MODEL,
    DEFAULT_SYS,
    MODEL_NAME,
    SEQ_LEN,
)


@torch.inference_mode()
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
    return_token_count: bool = False,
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

    if state is None:
        cache_dtype = amp_dtype if device.type == "cuda" else torch.float32
        layer_states = []
        for block in model.blocks:
            if isinstance(block.mixer, FastCausalAttention):
                layer_states.append((
                    torch.zeros(1, ATTN_HEADS, 2 * SEQ_LEN, D_MODEL // ATTN_HEADS, device=device, dtype=cache_dtype),
                    torch.zeros(1, ATTN_HEADS, 2 * SEQ_LEN, D_MODEL // ATTN_HEADS, device=device, dtype=cache_dtype),
                    0,
                    0,
                ))
            else:
                layer_states.append(None)
        state = (layer_states, 0)

    with cuda_autocast(enabled=(device.type == "cuda"), dtype=amp_dtype):
        logits, state = model(inp, state=state, logits_to_keep=1)

    next_logits = logits[:, -1, :].float()
    gen_ids: List[int] = []
    generated_token_count = 0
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
            # Sorting logits gives the same ordering as sorting probabilities
            # and avoids materializing the full unsorted probability tensor.
            sorted_logits, sorted_idx = torch.sort(next_logits / temperature, descending=True)
            sorted_probs = F.softmax(sorted_logits, dim=-1)
            cum_probs = torch.cumsum(sorted_probs, dim=-1)
            mask = (cum_probs - sorted_probs) > top_p
            sorted_probs[mask] = 0.0
            sorted_probs = sorted_probs / sorted_probs.sum(dim=-1, keepdim=True)
            sampled = torch.multinomial(sorted_probs, num_samples=1)
            next_id = int(sorted_idx.gather(-1, sampled).item())

        tok_t = torch.tensor([[next_id]], dtype=torch.long, device=device)
        with cuda_autocast(enabled=(device.type == "cuda"), dtype=amp_dtype):
            logits, state = model(tok_t, state=state, logits_to_keep=1)
        next_logits = logits[:, -1, :].float()
        generated_token_count += 1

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
    if return_token_count:
        return full_decoded, state, generated_token_count
    return full_decoded, state


def clone_state(state: Tuple[List[Any], int]) -> Tuple[List[Any], int]:
    layer_states, pos = state
    cloned = []
    for st in layer_states:
        if isinstance(st, tuple):
            cloned.append((st[0].clone(), st[1].clone(), *st[2:]))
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
                        torch.zeros(1, ATTN_HEADS, 2 * SEQ_LEN, D_MODEL // ATTN_HEADS, device=device, dtype=dt_c),
                        torch.zeros(1, ATTN_HEADS, 2 * SEQ_LEN, D_MODEL // ATTN_HEADS, device=device, dtype=dt_c),
                        0,
                        0,
                    ))
                else:
                    init_states.append(None)
            _, st = model(torch.tensor([ids], dtype=torch.long, device=device), state=(init_states, 0))
        return st

    sys_state = build_sys(current_sys)
    state = clone_state(sys_state)
    turn = 0

    print("\n" + "=" * 64)
    print(f"  {MODEL_NAME} 실시간 대화 모드 (max_len={SEQ_LEN})")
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


