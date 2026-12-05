import os
import gc
import sys
import math
import time
import random
import hashlib
import warnings
import argparse
import atexit
from concurrent.futures import ThreadPoolExecutor
import itertools
import subprocess
import re
from datetime import datetime
from typing import Optional, List, Tuple, Any

from .layers import NovaLM, FastCausalAttention, cuda_autocast, make_grad_scaler
from .data_pipeline import (
    fetch_pretrain_dialogues,
    fetch_sft_dialogues,
    build_bpe,
    encode_dialogue,
    encode_pretrain_dialogue,
)
from .inference import generate_reply, clone_state, chat_loop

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


class _TeeStream:
    """Keep training output visible while also writing it to a UTF-8 log."""

    def __init__(self, console, logfile):
        self.console = console
        self.logfile = logfile

    def write(self, text):
        self.console.write(text)
        self.logfile.write(text)
        self.logfile.flush()

    def flush(self):
        self.console.flush()
        self.logfile.flush()

    def isatty(self):
        return self.console.isatty()


def _start_training_log(path: str) -> str:
    path = os.path.abspath(path)
    parent = os.path.dirname(path)
    if parent:
        os.makedirs(parent, exist_ok=True)
    handle = open(path, "a", encoding="utf-8", buffering=1)
    previous = sys.stdout
    tee = _TeeStream(previous, handle)
    sys.stdout = tee

    def close_log():
        if sys.stdout is tee:
            sys.stdout = previous
        handle.close()

    atexit.register(close_log)
    print(f"\n===== nova.py run: {datetime.now().isoformat(timespec='seconds')} =====")
    print(f"[로그 저장] {path}")
    return path


# ---------------------------------------------------------------------
# 0. 호환 유틸
# ---------------------------------------------------------------------
class _CompatRMSNorm(nn.Module):
    def __init__(self, dim: int, eps: float = 1e-6):
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim))

def make_bucket_batches(encoded_list, pad_id: int, shuffle: bool = True, batch_size: int = BATCH_SIZE):
    items = list(encoded_list)
    if shuffle:
        items.sort(key=lambda x: len(x[0]) + random.randint(0, 24))
    else:
        items.sort(key=lambda x: len(x[0]))

    batches = [items[i : i + batch_size] for i in range(0, len(items), batch_size)]
    if shuffle:
        random.shuffle(batches)

    for b in batches:
        cur_bs = len(b)
        max_l = min(SEQ_LEN, ((max(len(x[0]) for x in b) + 15) // 16) * 16)
        x_ids = torch.full((cur_bs, max_l), pad_id, dtype=torch.long)
        w_mask = torch.zeros((cur_bs, max_l), dtype=torch.float32)
        for idx, (ids, ws) in enumerate(b):
            L = min(max_l, len(ids), len(ws))
            x_ids[idx, :L] = ids[:L].to(torch.long) if isinstance(ids, torch.Tensor) else torch.tensor(ids[:L], dtype=torch.long)
            w_mask[idx, :L] = ws[:L].to(torch.float32) if isinstance(ws, torch.Tensor) else torch.tensor(ws[:L], dtype=torch.float32)
        yield x_ids, w_mask


@torch.inference_mode()
def eval_val_loss(model, val_data, pad_id: int, device: torch.device, amp_dtype: torch.dtype) -> float:
    model.eval()
    tot_loss, tot_w = 0.0, 0.0
    # Length bucketing is useful for padding efficiency, but evaluating only
    # the first buckets would otherwise over-represent short examples.  Keep
    # the existing bounded evaluation cost while selecting examples across
    # the full validation length range deterministically.
    eval_data = list(val_data)
    if len(eval_data) > 17 * BATCH_SIZE:
        ordered = sorted(eval_data, key=lambda item: len(item[0]))
        indices = torch.linspace(0, len(ordered) - 1, steps=17 * BATCH_SIZE).long().tolist()
        eval_data = [ordered[i] for i in indices]

    for x_ids, w_mask in make_bucket_batches(eval_data, pad_id, shuffle=False):
        x_ids, w_mask = x_ids.to(device), w_mask.to(device)
        inp, tgt, wt = x_ids[:, :-1], x_ids[:, 1:], w_mask[:, 1:]
        with cuda_autocast(enabled=(device.type == "cuda"), dtype=amp_dtype):
            logits, _ = model(inp)
            loss_raw = F.cross_entropy(logits.float().reshape(-1, logits.size(-1)), tgt.reshape(-1), reduction="none")
        tot_loss += (loss_raw * wt.reshape(-1)).sum().item()
        tot_w += wt.sum().item()
    model.train()
    return tot_loss / max(1e-6, tot_w)


@torch.inference_mode()
# ---------------------------------------------------------------------
# 5. 데이터 캐시 준비 · 메인
# ---------------------------------------------------------------------
def prepare_stage_data(stage: str, retrain: bool = False):
    """Load cached tokenized data or stream, tokenize, and cache it."""
    cache_path = CACHE_PATH if stage == "sft" else PRETRAIN_CACHE_PATH
    if os.path.exists(cache_path) and os.path.exists(TOK_PATH) and not retrain:
        print(f"[캐시 로드] {stage} 토큰 데이터 불러오는 중 -> {cache_path}")
        tok = Tokenizer.from_file(TOK_PATH)
        cached = torch.load(cache_path, weights_only=True)
        if cached.get("stage") == stage:
            return tok, cached["train"], cached["val"]
        print(f"[캐시 무효화] 현재 단계({stage})와 다른 캐시입니다. 다시 인코딩합니다.")

    if stage == "pretrain":
        dialogues = fetch_pretrain_dialogues()
    else:
        dialogues = fetch_sft_dialogues()

    if not dialogues:
        raise RuntimeError(
            f"{stage} 데이터셋에서 학습 샘플을 가져오지 못했습니다. "
            "네트워크, 데이터셋 스키마, 로컬 캐시를 확인해 주세요."
        )

    # Auto mode's SFT phase reuses the pretraining tokenizer. Rebuilding
    # it would make the pretrained embedding and output head incompatible.
    if os.path.exists(TOK_PATH):
        tok = Tokenizer.from_file(TOK_PATH)
        print(f"[토크나이저 재사용] {TOK_PATH}")
    else:
        tokenizer_started = time.perf_counter()
        tok = build_bpe(dialogues)
        print(f"[토크나이저 시간] {time.perf_counter() - tokenizer_started:.1f}초")

    print(f"[인코딩] {stage} 데이터를 max_len={SEQ_LEN} BPE 토큰으로 정리 중...")
    encode_fn = encode_pretrain_dialogue if stage == "pretrain" else encode_dialogue
    worker_count = max(1, min(8, os.cpu_count() or 1))
    encoded_all = []
    encode_started = time.perf_counter()
    completed = 0
    with ThreadPoolExecutor(max_workers=worker_count, thread_name_prefix="nova-encode") as pool:
        for result in pool.map(encode_fn, dialogues, itertools.repeat(tok), chunksize=32):
            if stage == "pretrain":
                encoded_all.extend(result)
            elif result is not None:
                encoded_all.append(result)
            completed += 1
            if completed % 10000 == 0:
                elapsed = time.perf_counter() - encode_started
                rate = completed / max(elapsed, 1e-6)
                print(f"  - 인코딩 진행: {completed:,}건 ({rate:,.0f}건/초)")
    elapsed = time.perf_counter() - encode_started
    print(f"[인코딩 완료] {completed:,}건 처리, {len(encoded_all):,}개 sequence, {elapsed:.1f}초")

    # Free raw text strings immediately to reduce peak system RAM usage.
    del dialogues
    gc.collect()

    val_count = min(500, max(50, len(encoded_all) // 40))
    val_data, train_data = encoded_all[:val_count], encoded_all[val_count:]
    del encoded_all
    gc.collect()

    if not train_data or not val_data:
        raise RuntimeError(
            f"{stage} 데이터가 부족합니다: train={len(train_data)}, val={len(val_data)}. "
            "데이터셋 로딩 결과와 캐시를 확인해 주세요."
        )

    torch.save({"stage": stage, "train": train_data, "val": val_data}, cache_path)
    print(f"[캐시 저장] 학습 {len(train_data)}건 / 검증 {len(val_data)}건\n")
    return tok, train_data, val_data


def _positive_int(value: str) -> int:
    parsed = int(value)
    if parsed <= 0:
        raise argparse.ArgumentTypeError("must be a positive integer")
    return parsed


def _nonnegative_float(value: str) -> float:
    parsed = float(value)
    if parsed < 0:
        raise argparse.ArgumentTypeError("must be non-negative")
    return parsed


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="NOVA-LM 50M High-Speed Architecture")
    parser.add_argument("--stage", choices=("pretrain", "sft", "auto"), default="auto",
                        help="학습 단계: raw causal pretraining 또는 assistant SFT")
    parser.add_argument("--resume", action="store_true", help="기존 모델 이어서 추가 학습")
    parser.add_argument("--retrain", action="store_true", help="처음부터 다시 학습")
    parser.add_argument("--init-checkpoint", default=None,
                        help="초기 가중치로 불러올 체크포인트")
    parser.add_argument("--checkpoint", default=None, help="저장/로드할 체크포인트 경로")
    parser.add_argument("--pretrain-steps", type=_positive_int, default=50000,
                        help="auto 모드의 사전학습 스텝")
    parser.add_argument("--sft-steps", type=_positive_int, default=20000,
                        help="auto 모드의 SFT 스텝")
    parser.add_argument("--batch-size", type=_positive_int, default=BATCH_SIZE,
                        help="마이크로 배치 크기")
    parser.add_argument("--grad-accum", type=_positive_int, default=GRAD_ACCUM_STEPS,
                        help="그래디언트 누적 스텝 수")
    parser.add_argument("--hf-repo", default=None,
                        help="auto 완료 후 업로드할 Hugging Face 저장소")
    parser.add_argument("--private", action="store_true",
                        help="Hugging Face 저장소를 private으로 업로드")
    parser.add_argument("--steps", type=_positive_int, default=DEFAULT_STEPS, help="학습 스텝 수")
    parser.add_argument("--temp", type=_nonnegative_float, default=0.6, help="생성 온도")
    parser.add_argument("--log-file", default=os.path.join(PROJECT_ROOT, "nova_run.log"),
                        help="콘솔 출력 전체를 저장할 UTF-8 로그 파일 경로")
    return parser


def main():
    parser = build_parser()
    args = parser.parse_args()
    _start_training_log(args.log_file)

    # No arguments means: use an available final checkpoint, otherwise run
    # the complete pretrain -> SFT pipeline automatically.
    explicit_stage = "--stage" in sys.argv
    final_sft = SFT_CKPT_PATH
    if args.stage == "auto" and not explicit_stage and (os.path.exists(final_sft) or os.path.exists(CKPT_PATH)):
        args.stage = "sft"

    if args.stage == "auto":
        pretrain_ckpt = PRETRAIN_CKPT_PATH
        sft_ckpt = SFT_CKPT_PATH
        launcher = os.path.join(PROJECT_ROOT, "nova.py")

        print("[AUTO 1/2] 사전학습을 시작합니다.")
        subprocess.run([
            sys.executable, launcher,
            "--stage", "pretrain", "--retrain",
            "--steps", str(args.pretrain_steps),
            "--batch-size", str(args.batch_size),
            "--grad-accum", str(args.grad_accum),
            "--checkpoint", pretrain_ckpt,
            "--log-file", args.log_file,
        ], cwd=PROJECT_ROOT, check=True)

        print("[AUTO 2/2] SFT를 시작합니다.")
        subprocess.run([
            sys.executable, launcher,
            "--stage", "sft", "--retrain",
            "--init-checkpoint", pretrain_ckpt,
            "--steps", str(args.sft_steps),
            "--batch-size", str(args.batch_size),
            "--grad-accum", str(args.grad_accum),
            "--checkpoint", sft_ckpt,
            "--log-file", args.log_file,
        ], cwd=PROJECT_ROOT, check=True)

        if args.hf_repo:
            exporter = os.path.join(PROJECT_ROOT, "deploy", "export_hf.py")
            print(f"[AUTO 완료] Hugging Face 업로드: {args.hf_repo}")
            upload_cmd = [
                sys.executable, exporter,
                "--checkpoint", sft_ckpt,
                "--repo", args.hf_repo,
            ]
            if args.private:
                upload_cmd.append("--private")
            subprocess.run(upload_cmd, cwd=PROJECT_ROOT, check=True)
        else:
            print(f"[AUTO 완료] SFT 체크포인트: {sft_ckpt}")
        return

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device.type == "cuda":
        torch.set_float32_matmul_precision("high")
        use_bf16 = torch.cuda.is_bf16_supported()
        amp_dtype = torch.bfloat16 if use_bf16 else torch.float16
        use_fp16_scaler = not use_bf16
    else:
        amp_dtype = torch.float32
        use_fp16_scaler = False

    default_ckpt = PRETRAIN_CKPT_PATH if args.stage == "pretrain" else SFT_CKPT_PATH
    stage_ckpt = args.checkpoint or (CKPT_PATH if args.stage == "sft" and os.path.exists(CKPT_PATH) else default_ckpt)

    # A matching tokenizer and checkpoint are sufficient to continue the
    # selected stage automatically.  Explicit --retrain or --init-checkpoint
    # keeps the opt-out behavior for fresh experiments and stage transfers.
    if (
        os.path.exists(stage_ckpt)
        and os.path.exists(TOK_PATH)
        and not args.retrain
        and args.init_checkpoint is None
    ):
        args.resume = True
        print(f"[자동 이어학습] 토크나이저와 체크포인트를 사용합니다 -> {stage_ckpt}")

    tok, train_data, val_data = prepare_stage_data(args.stage, retrain=args.retrain)

    pad_id = tok.token_to_id("<|pad|>")
    sys_id = tok.token_to_id("<|system|>")
    end_id = tok.token_to_id("<|end|>")

    model = NovaLM().to(device)
    start_step = 0
    ckpt = None
    resume_path = stage_ckpt if args.resume else args.init_checkpoint
    if resume_path and os.path.exists(resume_path):
        ckpt = torch.load(resume_path, map_location=device, weights_only=True)
        model.load_state_dict(ckpt["state_dict"])
        start_step = ckpt.get("step", 0) if args.resume else 0
        print(f"[가중치 로드] {resume_path} (이전 스텝: {start_step})")

    n_params = sum(p.numel() for p in model.parameters())
    print(f"[NOVA-LM] {n_params/1e6:.2f}M 파라미터 | max_len={SEQ_LEN} | 1:1 하이브리드(4 NOVA + 4 SDPA) | 장치: {device} ({amp_dtype})")

    # CUDA 단일 커널 Fused AdamW 사용 시도
    try:
        optimizer = torch.optim.AdamW(
            model.parameters(), lr=LR, weight_decay=0.05, betas=(0.9, 0.95),
            fused=(device.type == "cuda"),
        )
    except Exception:
        optimizer = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=0.05, betas=(0.9, 0.95))

    # Optimizer 상태는 --resume(동일 스테이지 이어서 학습)일 때만 복원합니다.
    # --init-checkpoint(사전학습 가중치로 SFT를 새로 시작)인 경우에는
    # 이전 단계의 모멘텀 및 감쇠된 학습률 오염을 방지하기 위해 optimizer를 새로 초기화합니다.
    if args.resume and ckpt is not None and "optimizer" in ckpt:
        try:
            optimizer.load_state_dict(ckpt["optimizer"])
        except Exception:
            pass

    total_target = start_step + args.steps
    warmup = min(500, max(100, args.steps // 20))

    # 예전 체크포인트의 optimizer에는 이전 학습률이 들어 있다.
    # resume 시 새 스케줄의 시작점을 정확히 LR에 맞춘다.
    if args.resume:
        for group in optimizer.param_groups:
            group["lr"] = LR
            group["initial_lr"] = LR

    def lr_lambda(cur):
        if cur < warmup:
            return float(cur + 1) / float(warmup)
        prog = float(cur - warmup) / float(max(1, args.steps - warmup))
        return 0.1 + 0.9 * 0.5 * (1.0 + math.cos(math.pi * prog))

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)
    scaler = make_grad_scaler(use_fp16_scaler)

    batch_size = max(1, args.batch_size)
    grad_accum = max(1, args.grad_accum)

    def batch_stream():
        while True:
            for b in make_bucket_batches(train_data, pad_id, shuffle=True, batch_size=batch_size):
                yield b

    stream = batch_stream()
    model.train()

    # C++ JIT 워밍업 2스텝 (가중치/옵티마이저 상태는 변경하지 않음)
    for _ in range(2):
        x_ids, w_mask = next(stream)
        x_ids, w_mask = x_ids.to(device), w_mask.to(device)
        optimizer.zero_grad(set_to_none=True)
        with cuda_autocast(enabled=(device.type == "cuda"), dtype=amp_dtype):
            logits, _ = model(x_ids[:, :-1])
            loss_raw = F.cross_entropy(logits.float().reshape(-1, logits.size(-1)), x_ids[:, 1:].reshape(-1), reduction="none")
            loss = (loss_raw * w_mask[:, 1:].reshape(-1)).sum() / (w_mask[:, 1:].sum() + 1e-6)
        if use_fp16_scaler:
            scaler.scale(loss).backward()
        else:
            loss.backward()
    optimizer.zero_grad(set_to_none=True)

    if device.type == "cuda":
        torch.cuda.synchronize()
    t0 = time.time()
    t_win = t0
    ema_loss = None

    for step in range(start_step + 1, total_target + 1):
        optimizer.zero_grad(set_to_none=True)
        step_loss = 0.0
        for _ in range(grad_accum):
            x_ids, w_mask = next(stream)
            x_ids, w_mask = x_ids.to(device), w_mask.to(device)
            inp, tgt, wt = x_ids[:, :-1], x_ids[:, 1:], w_mask[:, 1:]

            with cuda_autocast(enabled=(device.type == "cuda"), dtype=amp_dtype):
                logits, _ = model(inp)
                loss_raw = F.cross_entropy(logits.float().reshape(-1, logits.size(-1)), tgt.reshape(-1), reduction="none")
                loss = (loss_raw * wt.reshape(-1)).sum() / (wt.sum() + 1e-6)
                scaled_loss = loss / grad_accum

            if use_fp16_scaler:
                scaler.scale(scaled_loss).backward()
            else:
                scaled_loss.backward()
            step_loss += loss.item() / grad_accum

        if use_fp16_scaler:
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            scaler.step(optimizer)
            scaler.update()
        else:
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
        scheduler.step()

        lv = step_loss
        ema_loss = lv if ema_loss is None else 0.9 * ema_loss + 0.1 * lv

        if step % 20 == 0 or step == start_step + 1:
            now = time.time()
            sps = 20.0 / max(1e-4, now - t_win) if step % 20 == 0 else 0.0
            t_win = now
            spd_str = f" | {sps:.2f} step/s" if sps > 0 else ""
            print(f"Step {step:4d}/{total_target} | Loss: {ema_loss:.4f}{spd_str} | 경과: {now - t0:.1f}s")

        if step % 250 == 0 or step == total_target:
            val_loss = eval_val_loss(model, val_data, pad_id, device, amp_dtype)
            print(f"  ── [검증 Step {step}] Val Loss: {val_loss:.4f} (PPL: {math.exp(min(10, val_loss)):.2f})")
            model.eval()
            with torch.inference_mode():
                if args.stage == "pretrain":
                    p_idx = (step // 250) % len(PRETRAIN_PROMPTS)
                    eval_prompts = [
                        PRETRAIN_PROMPTS[p_idx],
                        PRETRAIN_PROMPTS[(p_idx + 1) % len(PRETRAIN_PROMPTS)],
                    ]
                    for i, prompt_text in enumerate(eval_prompts, 1):
                        print(f"  ── [사전학습 이어쓰기 샘플 {i}] 입력: \"{prompt_text}\"")
                        print("  ── [NOVA] ", end="", flush=True)
                        generate_reply(
                            model, tok, None,
                            prompt_text,
                            device, amp_dtype, temperature=0.6, max_new_tokens=90,
                            prompt_mode="pretrain",
                        )
                        print("\n")
                else:
                    s_ids = [sys_id] + tok.encode(DEFAULT_SYS).ids + [end_id]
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
                        _, st = model(torch.tensor([s_ids], dtype=torch.long, device=device), state=(init_states, 0))

                    s_idx = (step // 250) % len(SFT_PROMPTS)
                    eval_prompts = [
                        SFT_PROMPTS[s_idx],
                        SFT_PROMPTS[(s_idx + 1) % len(SFT_PROMPTS)],
                    ]
                    for i, prompt_text in enumerate(eval_prompts, 1):
                        print(f"  ── [SFT 대화 샘플 {i}] 사용자: \"{prompt_text}\"")
                        print("  ── [NOVA] ", end="", flush=True)
                        generate_reply(
                            model, tok, clone_state(st),
                            prompt_text,
                            device, amp_dtype, temperature=0.6, max_new_tokens=100,
                            prompt_mode="sft",
                        )
                        print("\n")
            model.train()

        if step % 250 == 0 or step == total_target:
            torch.save({"step": step, "stage": args.stage, "state_dict": model.state_dict(), "optimizer": optimizer.state_dict()}, stage_ckpt)
            print(f"  ── [저장됨] -> {stage_ckpt}")

    # Pretraining is an intermediate stage in auto mode; do not open an
    # interactive prompt before the SFT subprocess can start.
    if args.stage == "pretrain":
        return
    chat_loop(model, tok, device, amp_dtype, args.temp)


if __name__ == "__main__":
    main()
