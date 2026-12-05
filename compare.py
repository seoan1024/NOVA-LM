"""Full-pipeline 1:1 comparison trainer: NOVA-LM (Hybrid) vs Pure Transformer.

Imports the core model, data pipeline, and evaluation utilities from ``nova``
and trains both architectures end-to-end (Pretrain -> SFT) with identical
data, hyperparameters, and step counts so both final models are produced and
compared fairly.
"""

import argparse
import atexit
import gc
import math
import os
import random
import sys
import time
from datetime import datetime
from typing import Dict, Any, Optional

import torch
import torch.nn.functional as F

from nova.config import (
    ATTN_EVERY,
    ATTN_HEADS,
    BATCH_SIZE,
    D_MODEL,
    DEFAULT_SYS,
    GRAD_ACCUM_STEPS,
    LR,
    PROJECT_ROOT,
    SEQ_LEN,
    SFT_PROMPTS,
)
from nova.layers import FastCausalAttention, NovaLM, cuda_autocast, make_grad_scaler
from nova.trainer import make_bucket_batches
from nova.inference import clone_state, generate_reply
from nova.trainer import eval_val_loss, prepare_stage_data


class TeeStream:
    """Write console output to the terminal and a UTF-8 log file."""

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


def start_run_log(path: str):
    path = os.path.abspath(path)
    parent = os.path.dirname(path)
    if parent:
        os.makedirs(parent, exist_ok=True)
    handle = open(path, "a", encoding="utf-8", buffering=1)
    previous = sys.stdout
    tee = TeeStream(previous, handle)
    sys.stdout = tee

    def close_log():
        if sys.stdout is tee:
            sys.stdout = previous
        handle.close()

    atexit.register(close_log)
    print(f"\n===== compare.py run: {datetime.now().isoformat(timespec='seconds')} =====")
    print(f"[로그 저장] {path}")
    return path


def _positive_int(value: str) -> int:
    parsed = int(value)
    if parsed <= 0:
        raise argparse.ArgumentTypeError("must be a positive integer")
    return parsed


def set_seed(seed: int) -> None:
    random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def get_device_and_dtype():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device.type == "cuda":
        torch.set_float32_matmul_precision("high")
        use_bf16 = torch.cuda.is_bf16_supported()
        amp_dtype = torch.bfloat16 if use_bf16 else torch.float16
        use_fp16_scaler = not use_bf16
    else:
        amp_dtype = torch.float32
        use_fp16_scaler = False
    return device, amp_dtype, use_fp16_scaler


def train_single_stage(
    name: str,
    attn_every: int,
    stage: str,
    steps: int,
    tok,
    train_data,
    val_data,
    ckpt_path: str,
    init_ckpt_path: Optional[str],
    batch_size: int,
    grad_accum: int,
    eval_every: int,
    seed: int,
    device: torch.device,
    amp_dtype: torch.dtype,
    use_fp16_scaler: bool,
) -> Dict[str, Any]:
    set_seed(seed)
    pad_id = tok.token_to_id("<|pad|>")

    model = NovaLM(attn_every=attn_every).to(device)
    if init_ckpt_path and os.path.exists(init_ckpt_path):
        ckpt = torch.load(init_ckpt_path, map_location=device, weights_only=True)
        model.load_state_dict(ckpt["state_dict"])
        print(f"[{name} | {stage}] 초기 가중치 로드 -> {init_ckpt_path}")

    n_params = sum(p.numel() for p in model.parameters())
    print(f"\n{'=' * 72}")
    print(f"  [{name}] Stage: {stage.upper()} | Params: {n_params / 1e6:.2f}M | Steps: {steps}")
    print(f"{'=' * 72}")

    try:
        optimizer = torch.optim.AdamW(
            model.parameters(),
            lr=LR,
            weight_decay=0.05,
            betas=(0.9, 0.95),
            fused=(device.type == "cuda"),
        )
    except Exception:
        optimizer = torch.optim.AdamW(
            model.parameters(),
            lr=LR,
            weight_decay=0.05,
            betas=(0.9, 0.95),
        )

    warmup = min(500, max(100, steps // 20))

    def lr_lambda(cur: int) -> float:
        if cur < warmup:
            return float(cur + 1) / float(warmup)
        prog = float(cur - warmup) / float(max(1, steps - warmup))
        return 0.1 + 0.9 * 0.5 * (1.0 + math.cos(math.pi * prog))

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)
    scaler = make_grad_scaler(use_fp16_scaler)

    def batch_stream():
        while True:
            for b in make_bucket_batches(train_data, pad_id, shuffle=True, batch_size=batch_size):
                yield b

    stream = batch_stream()
    model.train()

    # 2-step JIT/allocator warmup without mutating weights
    for _ in range(2):
        x_ids, w_mask = next(stream)
        x_ids, w_mask = x_ids.to(device), w_mask.to(device)
        optimizer.zero_grad(set_to_none=True)
        with cuda_autocast(enabled=(device.type == "cuda"), dtype=amp_dtype):
            logits, _ = model(x_ids[:, :-1])
            loss_raw = F.cross_entropy(
                logits.float().reshape(-1, logits.size(-1)),
                x_ids[:, 1:].reshape(-1),
                reduction="none",
            )
            loss = (loss_raw * w_mask[:, 1:].reshape(-1)).sum() / (w_mask[:, 1:].sum() + 1e-6)
        if use_fp16_scaler:
            scaler.scale(loss).backward()
        else:
            loss.backward()
    optimizer.zero_grad(set_to_none=True)

    if device.type == "cuda":
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats(device)

    t0 = time.time()
    t_win = t0
    ema_loss = None
    total_tokens = 0
    last_val_loss = float("nan")

    for step in range(1, steps + 1):
        optimizer.zero_grad(set_to_none=True)
        step_loss = 0.0
        for _ in range(grad_accum):
            x_ids, w_mask = next(stream)
            x_ids, w_mask = x_ids.to(device), w_mask.to(device)
            inp, tgt, wt = x_ids[:, :-1], x_ids[:, 1:], w_mask[:, 1:]
            total_tokens += int((wt > 0).sum().item())

            with cuda_autocast(enabled=(device.type == "cuda"), dtype=amp_dtype):
                logits, _ = model(inp)
                loss_raw = F.cross_entropy(
                    logits.float().reshape(-1, logits.size(-1)),
                    tgt.reshape(-1),
                    reduction="none",
                )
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

        ema_loss = step_loss if ema_loss is None else 0.9 * ema_loss + 0.1 * step_loss

        if step % 20 == 0 or step == 1:
            now = time.time()
            sps = 20.0 / max(1e-4, now - t_win) if step % 20 == 0 else 0.0
            t_win = now
            spd_str = f" | {sps:.2f} step/s" if sps > 0 else ""
            print(f"[{name}] Step {step:5d}/{steps} | Loss: {ema_loss:.4f}{spd_str} | 경과: {now - t0:.1f}s")

        if step % eval_every == 0 or step == steps:
            last_val_loss = eval_val_loss(model, val_data, pad_id, device, amp_dtype)
            ppl = math.exp(min(10.0, last_val_loss))
            print(f"  ── [{name} Step {step}] Val Loss: {last_val_loss:.4f} (PPL: {ppl:.2f})")
            torch.save(
                {"step": step, "stage": stage, "attn_every": attn_every,
                 "state_dict": model.state_dict()},
                ckpt_path,
            )

    if device.type == "cuda":
        torch.cuda.synchronize()
    elapsed = time.time() - t0
    peak_vram_mb = (
        torch.cuda.max_memory_allocated(device) / (1024 ** 2)
        if device.type == "cuda"
        else 0.0
    )

    stats = {
        "name": name,
        "stage": stage,
        "params_m": n_params / 1e6,
        "steps": steps,
        "elapsed_s": elapsed,
        "step_per_s": steps / max(1e-4, elapsed),
        "tok_per_s": total_tokens / max(1e-4, elapsed),
        "peak_vram_mb": peak_vram_mb,
        "train_ema_loss": ema_loss if ema_loss is not None else float("nan"),
        "val_loss": last_val_loss,
        "ppl": math.exp(min(10.0, last_val_loss)),
        "checkpoint": ckpt_path,
    }

    del model, optimizer, scheduler, scaler
    gc.collect()
    if device.type == "cuda":
        torch.cuda.empty_cache()

    return stats


@torch.inference_mode()
def generate_side_by_side(
    nova_ckpt: str,
    base_ckpt: str,
    tok,
    device: torch.device,
    amp_dtype: torch.dtype,
    num_prompts: int = 4,
) -> None:
    sys_id = tok.token_to_id("<|system|>")
    end_id = tok.token_to_id("<|end|>")

    def load_for_eval(path: str, attn_every: int):
        ckpt = torch.load(path, map_location=device, weights_only=True)
        model = NovaLM(attn_every=attn_every).to(device)
        model.load_state_dict(ckpt["state_dict"])
        model.eval()
        s_ids = [sys_id] + tok.encode(DEFAULT_SYS).ids + [end_id]
        dt_c = amp_dtype if device.type == "cuda" else torch.float32
        init_states = []
        for blk in model.blocks:
            if isinstance(blk.mixer, FastCausalAttention):
                init_states.append((
                    torch.zeros(1, ATTN_HEADS, 0, D_MODEL // ATTN_HEADS, device=device, dtype=dt_c),
                    torch.zeros(1, ATTN_HEADS, 0, D_MODEL // ATTN_HEADS, device=device, dtype=dt_c),
                ))
            else:
                init_states.append(None)
        with cuda_autocast(enabled=(device.type == "cuda"), dtype=amp_dtype):
            _, st = model(torch.tensor([s_ids], dtype=torch.long, device=device), state=(init_states, 0))
        return model, st

    nova_model, nova_st = load_for_eval(nova_ckpt, ATTN_EVERY)
    base_model, base_st = load_for_eval(base_ckpt, 1)

    print("\n" + "=" * 72)
    print("  최종 SFT 모델 생성 품질 1:1 비교")
    print("=" * 72)
    for prompt in SFT_PROMPTS[:num_prompts]:
        print(f"\n[질문] {prompt}")
        nova_out, _ = generate_reply(
            nova_model, tok, clone_state(nova_st), prompt, device, amp_dtype,
            temperature=0.6, max_new_tokens=120, stream_print=False, prompt_mode="sft",
        )
        base_out, _ = generate_reply(
            base_model, tok, clone_state(base_st), prompt, device, amp_dtype,
            temperature=0.6, max_new_tokens=120, stream_print=False, prompt_mode="sft",
        )
        print(f"  - NOVA-LM (Hybrid)  : {nova_out}")
        print(f"  - Baseline (Transf.): {base_out}")


def print_summary_table(results):
    print("\n" + "=" * 88)
    print("  1:1 학습 결과 성적표 (동일 데이터 · 동일 스텝 · 동일 코어)")
    print("=" * 88)
    header = f"{'모델':<20} | {'단계':<8} | {'파라미터':>8} | {'속도(st/s)':>10} | {'VRAM(MB)':>9} | {'Val Loss':>8} | {'PPL':>7}"
    print(header)
    print("-" * len(header))
    for r in results:
        print(
            f"{r['name']:<20} | {r['stage']:<8} | {r['params_m']:>7.2f}M | "
            f"{r['step_per_s']:>10.2f} | {r['peak_vram_mb']:>9.1f} | "
            f"{r['val_loss']:>8.4f} | {r['ppl']:>7.2f}"
        )
    print("=" * 88)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="NOVA-LM vs Pure Transformer 1:1 Full Training Comparison")
    parser.add_argument("--pretrain-steps", type=_positive_int, default=50000, help="사전학습 스텝 (nova.py 기본값과 동일: 50000)")
    parser.add_argument("--sft-steps", type=_positive_int, default=20000, help="SFT 스텝 (nova.py 기본값과 동일: 20000)")
    parser.add_argument("--batch-size", type=_positive_int, default=BATCH_SIZE, help="마이크로 배치 크기")
    parser.add_argument("--grad-accum", type=_positive_int, default=GRAD_ACCUM_STEPS, help="그래디언트 누적 스텝")
    parser.add_argument("--eval-every", type=_positive_int, default=250, help="검증 및 체크포인트 저장 주기")
    parser.add_argument("--seed", type=int, default=42, help="공정 비교용 고정 난수 시드")
    parser.add_argument("--retrain", action="store_true", help="데이터 캐시 무시하고 새로 생성")
    parser.add_argument("--log-file", default=os.path.join(PROJECT_ROOT, "compare_run.log"),
                        help="콘솔 출력을 함께 저장할 UTF-8 로그 파일 경로")
    return parser


def main():
    args = build_parser().parse_args()
    start_run_log(args.log_file)

    device, amp_dtype, use_fp16_scaler = get_device_and_dtype()
    print(f"[비교 학습 환경] 장치: {device} ({amp_dtype}) | batch_size={args.batch_size} | grad_accum={args.grad_accum}")
    print(f"[동일 학습량] Pretrain: {args.pretrain_steps} steps -> SFT: {args.sft_steps} steps")

    nova_pre_ckpt = os.path.join(PROJECT_ROOT, "compare_nova_pretrain.pt")
    nova_sft_ckpt = os.path.join(PROJECT_ROOT, "compare_nova_sft.pt")
    base_pre_ckpt = os.path.join(PROJECT_ROOT, "compare_baseline_pretrain.pt")
    base_sft_ckpt = os.path.join(PROJECT_ROOT, "compare_baseline_sft.pt")

    results = []

    # 1. Pretrain stage (same data & tokenizer for both models)
    tok, pre_train, pre_val = prepare_stage_data("pretrain", retrain=args.retrain)
    results.append(train_single_stage(
        "NOVA-LM (Hybrid)", ATTN_EVERY, "pretrain", args.pretrain_steps,
        tok, pre_train, pre_val, nova_pre_ckpt, None,
        args.batch_size, args.grad_accum, args.eval_every, args.seed,
        device, amp_dtype, use_fp16_scaler,
    ))
    results.append(train_single_stage(
        "Baseline (Transf.)", 1, "pretrain", args.pretrain_steps,
        tok, pre_train, pre_val, base_pre_ckpt, None,
        args.batch_size, args.grad_accum, args.eval_every, args.seed,
        device, amp_dtype, use_fp16_scaler,
    ))
    del pre_train, pre_val
    gc.collect()

    # 2. SFT stage (same data & pretrained checkpoints)
    tok, sft_train, sft_val = prepare_stage_data("sft", retrain=args.retrain)
    results.append(train_single_stage(
        "NOVA-LM (Hybrid)", ATTN_EVERY, "sft", args.sft_steps,
        tok, sft_train, sft_val, nova_sft_ckpt, nova_pre_ckpt,
        args.batch_size, args.grad_accum, args.eval_every, args.seed,
        device, amp_dtype, use_fp16_scaler,
    ))
    results.append(train_single_stage(
        "Baseline (Transf.)", 1, "sft", args.sft_steps,
        tok, sft_train, sft_val, base_sft_ckpt, base_pre_ckpt,
        args.batch_size, args.grad_accum, args.eval_every, args.seed,
        device, amp_dtype, use_fp16_scaler,
    ))
    del sft_train, sft_val
    gc.collect()

    print_summary_table(results)
    generate_side_by_side(nova_sft_ckpt, base_sft_ckpt, tok, device, amp_dtype)
    print(f"\n[완료] 최종 모델 저장됨:")
    print(f"  - NOVA-LM  : {nova_sft_ckpt}")
    print(f"  - Baseline : {base_sft_ckpt}")


if __name__ == "__main__":
    main()
