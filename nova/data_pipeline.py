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
    TOKENIZER_MAX_TEXTS,
    TOKENIZER_MAX_CHARS,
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

# ---------------------------------------------------------------------
# 3. 고품질 한국어 데이터셋 & 무오류 스마트 인코딩
# ---------------------------------------------------------------------
def _text_fingerprint(text: str) -> bytes:
    normalized = " ".join(text.split()).lower()
    return hashlib.blake2b(normalized.encode("utf-8", errors="ignore"), digest_size=16).digest()


def _is_quality_text(text: str, min_len: int = 2) -> bool:
    s = text.strip()
    if len(s) < min_len:
        return False
    if len(s) >= 20 and len(set(s)) <= 3:
        return False
    return True


def fetch_sft_dialogues() -> List[List[Tuple[str, str]]]:
    """Load Korean SFT dialogues and instruction tuning datasets.

    Datasets:
    When MAX_SAMPLES is set, the three sources are capped at approximately
    45/20/35 percent of that cap.  With MAX_SAMPLES=None, each source is
    read until exhaustion and the final mixture is data-dependent.
    """
    dialogues: List[List[Tuple[str, str]]] = []
    seen_hashes = set()
    os.makedirs(DATASET_CACHE_DIR, exist_ok=True)
    print(f"[데이터 수집] 한국어 SFT 데이터셋 3종 로컬 캐시 로드 중 -> {DATASET_CACHE_DIR}")

    def _add_dialogue(turns: List[Tuple[str, str]]) -> bool:
        key_text = "\n".join(f"{r}:{c}" for r, c in turns if r != "system")
        if not _is_quality_text(key_text, min_len=4):
            return False
        fp = _text_fingerprint(key_text)
        if fp in seen_hashes:
            return False
        seen_hashes.add(fp)
        dialogues.append(turns)
        return True

    # 1. BCCard/gemma-4-31B-korean-on-policy-150k (On-policy 인스트럭션 & 추론 데이터)
    try:
        ds = load_dataset("BCCard/gemma-4-31B-korean-on-policy-150k", split="train", cache_dir=DATASET_CACHE_DIR)
        cnt = 0
        target_bccard = int(MAX_SAMPLES * 0.45) if MAX_SAMPLES is not None else None
        for row in ds:
            # Handle messages list format if present
            if "messages" in row and isinstance(row["messages"], list) and row["messages"]:
                turns = [(m.get("role", ""), str(m.get("content", "")).strip())
                         for m in row["messages"]
                         if isinstance(m, dict) and m.get("role") in ("system", "user", "assistant") and str(m.get("content", "")).strip()]
                if turns and turns[0][0] == "system":
                    turns[0] = ("system", DEFAULT_SYS)
                elif turns:
                    turns.insert(0, ("system", DEFAULT_SYS))
                if any(r == "user" for r, _ in turns) and any(r == "assistant" for r, _ in turns):
                    if _add_dialogue(turns):
                        cnt += 1
            # Handle instruction / output format
            elif "instruction" in row and "output" in row:
                inst = str(row.get("instruction", "")).strip()
                inp = str(row.get("input", "")).strip()
                out = str(row.get("output", "")).strip()
                if inst and out:
                    q = f"{inst}\n{inp}".strip() if inp else inst
                    if _add_dialogue([("system", DEFAULT_SYS), ("user", q), ("assistant", out)]):
                        cnt += 1
            elif "prompt" in row and "response" in row:
                p = str(row.get("prompt", "")).strip()
                r = str(row.get("response", "")).strip()
                if p and r:
                    if _add_dialogue([("system", DEFAULT_SYS), ("user", p), ("assistant", r)]):
                        cnt += 1
            if target_bccard is not None and cnt >= target_bccard:
                break
        print(f"  - BCCard/gemma-4-31B-korean-on-policy-150k: {cnt}건")
    except Exception as e:
        print(f"  - [경고] BCCard/gemma-4-31B-korean-on-policy-150k 로드 건너뜀: {e}")

    # 2. beomi/KoAlpaca-v1.1a (한국어 지시학습 데이터)
    try:
        ds = load_dataset("beomi/KoAlpaca-v1.1a", split="train", cache_dir=DATASET_CACHE_DIR)
        cnt = 0
        target_koalpaca = int(MAX_SAMPLES * 0.20) if MAX_SAMPLES is not None else None
        for row in ds:
            inst = str(row.get("instruction", "")).strip()
            inp = str(row.get("input", "")).strip()
            out = str(row.get("output", "")).strip()
            if inst and out:
                q = f"{inst}\n{inp}".strip() if inp else inst
                if _add_dialogue([("system", DEFAULT_SYS), ("user", q), ("assistant", out)]):
                    cnt += 1
            if target_koalpaca is not None and cnt >= target_koalpaca:
                break
        print(f"  - beomi/KoAlpaca-v1.1a: {cnt}건")
    except Exception as e:
        print(f"  - [경고] beomi/KoAlpaca-v1.1a 건너뜀: {e}")

    # 3. mkd-chanwoo/aihub_conversation (AI Hub 일상대화 멀티턴 ChatML 데이터)
    try:
        # The dataset repository currently contains a manifest row whose nested
        # metadata schema differs from the actual conversation rows.  Loading
        # the published JSONL shard directly avoids that Arrow cast failure
        # while keeping the same AI Hub conversation corpus.
        aihub_shard = (
            "https://huggingface.co/datasets/mkd-chanwoo/aihub_conversation/"
            "resolve/main/aihub_daily_conversation_shard_0000.jsonl"
        )
        ds = load_dataset(
            "json", data_files={"train": aihub_shard}, split="train",
            cache_dir=DATASET_CACHE_DIR,
        )
        cnt = 0
        target_aihub = int(MAX_SAMPLES * 0.35) if MAX_SAMPLES is not None else None
        chatml_pattern = re.compile(r"<\|im_start\|>\s*([a-zA-Z0-9_\-]+)\s*\n(.*?)<\|im_end\|>", re.DOTALL)
        for row in ds:
            text = str(row.get("text", "")).strip()
            turns: List[Tuple[str, str]] = []
            if text:
                matches = chatml_pattern.findall(text)
                for role, content in matches:
                    role_clean = role.strip().lower()
                    content_clean = content.strip()
                    if not content_clean:
                        continue
                    if role_clean == "system":
                        turns.append(("system", DEFAULT_SYS))
                    elif role_clean in ("user", "human"):
                        turns.append(("user", content_clean))
                    elif role_clean in ("assistant", "gpt", "bot"):
                        turns.append(("assistant", content_clean))
            elif "messages" in row and isinstance(row["messages"], list):
                for m in row["messages"]:
                    if isinstance(m, dict):
                        r = str(m.get("role", "")).lower()
                        c = str(m.get("content", "")).strip()
                        if r in ("system", "user", "assistant") and c:
                            turns.append((r, c))

            if turns and turns[0][0] == "system":
                turns[0] = ("system", DEFAULT_SYS)
            elif turns:
                turns.insert(0, ("system", DEFAULT_SYS))

            if any(r == "user" for r, _ in turns) and any(r == "assistant" for r, _ in turns):
                if _add_dialogue(turns):
                    cnt += 1
            if target_aihub is not None and cnt >= target_aihub:
                break
        print(f"  - mkd-chanwoo/aihub_conversation: {cnt}건")
    except Exception as e:
        print(f"  - [경고] mkd-chanwoo/aihub_conversation 건너뜀: {e}")

    random.Random(42).shuffle(dialogues)
    print(f"[데이터 완료] 총 {len(dialogues)}건 준비됨 (중복 제거 적용)\n")
    return dialogues


def fetch_pretrain_dialogues() -> List[List[Tuple[str, str]]]:
    """Load general Korean educational text for language-model pretraining.

    Uses 'eliceai/korean-webtext-edu', cached locally under DATASET_CACHE_DIR,
    filtering for educational quality and length.
    """
    dialogues: List[List[Tuple[str, str]]] = []
    seen_hashes = set()
    os.makedirs(DATASET_CACHE_DIR, exist_ok=True)
    print(f"[사전학습 데이터] eliceai/korean-webtext-edu 로컬 캐시 로드 중 -> {DATASET_CACHE_DIR}")
    try:
        # The repository also contains a tiny data-00000-of-00001.arrow
        # metadata artifact alongside the 18 real shards.  The bundled loader
        # tries to concatenate both and raises a mixed string/float TypeError.
        # Read only the real Arrow shards; this preserves the same web-text
        # pretraining corpus and does not switch to streaming or a fallback.
        webtext_shards = [
            f"hf://datasets/eliceai/korean-webtext-edu/"
            f"data-{i:05d}-of-00018.arrow"
            for i in range(18)
        ]
        ds = load_dataset(
            "arrow", data_files={"train": webtext_shards}, split="train",
            cache_dir=DATASET_CACHE_DIR,
        )
        cnt = 0
        for row in ds:
            text = str(row.get("text", "")).strip()
            # If educational score is available, prioritize higher-quality documents (score >= 2.0)
            score = row.get("score")
            if score is not None:
                try:
                    if float(score) < 2.0:
                        continue
                except (ValueError, TypeError):
                    pass

            if _is_quality_text(text, min_len=80):
                fp = _text_fingerprint(text)
                if fp in seen_hashes:
                    continue
                seen_hashes.add(fp)
                dialogues.append([("assistant", text)])
                cnt += 1
                if cnt % 50000 == 0:
                    print(f"  - 필터링 진행 중: {cnt}건 수집됨...")
                if MAX_SAMPLES is not None and cnt >= MAX_SAMPLES:
                    break
        print(f"  - korean-webtext-edu: {len(dialogues)}건")
    except Exception as e:
        print(f"  - [경고] korean-webtext-edu 로드 실패: {e}")
        print("  - SFT 대화 데이터를 사전학습 fallback으로 사용합니다.")
        dialogues = fetch_sft_dialogues()
    random.Random(42).shuffle(dialogues)
    print(f"[사전학습 데이터 완료] 총 {len(dialogues)}건 준비됨\n")
    return dialogues


# Backward-compatible name for external scripts.
fetch_real_korean_dialogues = fetch_sft_dialogues


SPECIAL_TOKENS = ["<|pad|>", "<|system|>", "<|user|>", "<|assistant|>", "<|end|>", "<|unk|>"]


def build_bpe(dialogues: List[List[Tuple[str, str]]]) -> Tokenizer:
    print(
        f"[BPE 토크나이저] {VOCAB_SIZE} 어휘 학습 중 "
        f"(대표 텍스트 최대 {TOKENIZER_MAX_TEXTS:,}건, 문서당 {TOKENIZER_MAX_CHARS:,}자)..."
    )
    tok = Tokenizer(models.BPE(unk_token="<|unk|>"))
    tok.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
    tok.decoder = decoders.ByteLevel()
    trainer = trainers.BpeTrainer(vocab_size=VOCAB_SIZE, min_frequency=2, special_tokens=SPECIAL_TOKENS)

    seen = 0

    def text_iter():
        nonlocal seen
        for turns in dialogues:
            for _, text in turns:
                text = text.strip()
                if not text:
                    continue
                if len(text) > TOKENIZER_MAX_CHARS:
                    text = text[:TOKENIZER_MAX_CHARS]
                yield text
                seen += 1
                if seen >= TOKENIZER_MAX_TEXTS:
                    return

    tok.train_from_iterator(text_iter(), trainer=trainer)
    tok.save(TOK_PATH)
    print(f"[BPE 완료] {seen:,}건의 대표 텍스트로 {TOK_PATH} 저장")
    return tok


def encode_dialogue(turns: List[Tuple[str, str]], tok: Tokenizer):
    sys_id = tok.token_to_id("<|system|>")
    usr_id = tok.token_to_id("<|user|>")
    ast_id = tok.token_to_id("<|assistant|>")
    end_id = tok.token_to_id("<|end|>")

    sys_body = tok.encode(turns[0][1]).ids[:128] if (turns and turns[0][0] == "system") else tok.encode(DEFAULT_SYS).ids[:128]
    ids = [sys_id] + sys_body + [end_id]
    weights = [0.05] + [0.10] * len(sys_body) + [0.05]
    rem = SEQ_LEN - len(ids)

    i = 1 if (turns and turns[0][0] == "system") else 0
    kept_pairs = 0
    while i < len(turns):
        role, content = turns[i]
        if role == "user" and i + 1 < len(turns) and turns[i + 1][0] == "assistant":
            u_body = tok.encode(content).ids
            a_body = tok.encode(turns[i + 1][1]).ids
            pair_len = len(u_body) + len(a_body) + 4
            if pair_len <= rem:
                ids.extend([usr_id] + u_body + [end_id, ast_id] + a_body + [end_id])
                weights.extend([0.05] + [0.15] * len(u_body) + [0.05, 0.05] + [1.0] * len(a_body) + [1.0])
                rem -= pair_len
                kept_pairs += 1
                i += 2
            elif kept_pairs == 0 and rem >= 24:
                u_cap = min(len(u_body), max(4, rem // 2 - 2))
                u_slice = u_body[:u_cap]
                a_cap = max(0, rem - len(u_slice) - 4)
                a_slice = a_body[:a_cap]
                if len(u_slice) >= 3 and len(a_slice) >= 8:
                    ids.extend([usr_id] + u_slice + [end_id, ast_id] + a_slice + [end_id])
                    weights.extend([0.05] + [0.15] * len(u_slice) + [0.05, 0.05] + [1.0] * len(a_slice) + [1.0])
                    kept_pairs += 1
                break
            else:
                break
        else:
            i += 1

    if kept_pairs == 0 or len(ids) < 16:
        return None
    assert len(ids) == len(weights) and len(ids) <= SEQ_LEN
    return torch.tensor(ids, dtype=torch.int32), torch.tensor(weights, dtype=torch.float16)


def encode_pretrain_dialogue(turns: List[Tuple[str, str]], tok: Tokenizer):
    """Pack plain text; the SFT chat template is intentionally excluded."""
    end_id = tok.token_to_id("<|end|>")
    ids: List[int] = []
    for _, text in turns:
        if not text.strip():
            continue
        ids.extend([*tok.encode(text).ids, end_id])

    chunks = []
    for start in range(0, len(ids), SEQ_LEN):
        chunk = ids[start : start + SEQ_LEN]
        if len(chunk) >= 16:
            chunks.append((
                torch.tensor(chunk, dtype=torch.int32),
                torch.ones(len(chunk), dtype=torch.float16),
            ))
    return chunks


# ---------------------------------------------------------------------
# 4. 배치 · 평가 · 스트리밍 채팅
# ---------------------------------------------------------------------
