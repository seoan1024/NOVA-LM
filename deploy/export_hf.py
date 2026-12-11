"""Export NOVA-LM artifacts and optionally upload them to Hugging Face Hub."""

import argparse
import json
import os
import shutil
import sys
from pathlib import Path

import torch

# Make ``python deploy/export_hf.py`` work from the repository root.
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from nova.config import (
    ATTN_EVERY,
    ATTN_HEADS,
    CAVITY_BOUNCES,
    CKPT_PATH,
    D_MODEL,
    FFN_HIDDEN,
    N_LAYERS,
    SCATTER_DIM,
    SCATTER_HEADS,
    SEQ_LEN,
    SFT_CKPT_PATH,
    TOK_PATH,
    VOCAB_SIZE,
)
from nova.model import NovaLM


def main() -> None:
    # 학습 완료 산출물인 nova_500m_sft.pt를 최우선 기본값으로 사용하고, 레거시 nova_500m_ckpt.pt를 대체 경로로 지원합니다.
    default_ckpt = SFT_CKPT_PATH if os.path.exists(SFT_CKPT_PATH) else (CKPT_PATH if os.path.exists(CKPT_PATH) else SFT_CKPT_PATH)

    parser = argparse.ArgumentParser(description="Export NOVA-LM for Hugging Face")
    parser.add_argument("--checkpoint", default=default_ckpt, help=f"체크포인트 경로 (기본값: {default_ckpt})")
    parser.add_argument("--output", default="dist/nova-500m")
    parser.add_argument("--repo", default=None, help="예: seoan1024/nova-500m")
    parser.add_argument("--private", action="store_true")
    args = parser.parse_args()

    if not os.path.exists(args.checkpoint):
        print(f"[오류] 체크포인트 파일을 찾을 수 없습니다: {args.checkpoint}")
        print("  먼저 python nova.py를 실행하여 모델을 학습하거나 --checkpoint <경로>를 지정해 주세요.")
        sys.exit(1)

    if not os.path.exists(TOK_PATH):
        print(f"[오류] 토크나이저 파일을 찾을 수 없습니다: {TOK_PATH}")
        sys.exit(1)

    out = Path(args.output)
    out.mkdir(parents=True, exist_ok=True)
    ckpt = torch.load(args.checkpoint, map_location="cpu", weights_only=True)
    model = NovaLM()
    model.load_state_dict(ckpt["state_dict"])
    torch.save(model.state_dict(), out / "pytorch_model.bin")
    shutil.copyfile(TOK_PATH, out / "tokenizer.json")
    (out / "special_tokens_map.json").write_text(json.dumps({
        "eos_token": "<|end|>",
        "pad_token": "<|pad|>",
        "unk_token": "<|unk|>",
        "additional_special_tokens": ["<|system|>", "<|user|>", "<|assistant|>"],
    }, ensure_ascii=False, indent=2), encoding="utf-8")
    (out / "tokenizer_config.json").write_text(json.dumps({
        "tokenizer_class": "PreTrainedTokenizerFast",
        "model_max_length": SEQ_LEN,
        "eos_token": "<|end|>",
        "pad_token": "<|pad|>",
        "unk_token": "<|unk|>",
        "additional_special_tokens": ["<|system|>", "<|user|>", "<|assistant|>"],
    }, ensure_ascii=False, indent=2), encoding="utf-8")
    deploy_dir = Path(__file__).resolve().parent
    shutil.copyfile(deploy_dir / "configuration_nova.py", out / "configuration_nova.py")
    shutil.copyfile(deploy_dir / "modeling_nova.py", out / "modeling_nova.py")
    (out / "config.json").write_text(json.dumps({
        "model_type": "nova",
        "architectures": ["NovaForCausalLM"],
        "auto_map": {
            "AutoConfig": "configuration_nova.NovaConfig",
            "AutoModelForCausalLM": "modeling_nova.NovaForCausalLM",
        },
        "vocab_size": VOCAB_SIZE,
        "hidden_size": D_MODEL,
        "num_hidden_layers": N_LAYERS,
        "num_attention_heads": ATTN_HEADS,
        "scatter_dim": SCATTER_DIM,
        "scatter_heads": SCATTER_HEADS,
        "attn_every": ATTN_EVERY,
        "intermediate_size": FFN_HIDDEN,
        "cavity_bounces": CAVITY_BOUNCES,
        "max_position_embeddings": SEQ_LEN,
        "tie_word_embeddings": True,
        "pad_token_id": 0,
        "eos_token_id": 4,
        "torch_dtype": "float32",
        "checkpoint_stage": ckpt.get("stage", "unknown"),
    }, ensure_ascii=False, indent=2), encoding="utf-8")
    (out / "README.md").write_text(
        "# NOVA-500M\n\nNOVA-LM checkpoint by seoan1024.\n"
        "Load with `AutoModelForCausalLM.from_pretrained(..., trust_remote_code=True)`.\n",
        encoding="utf-8",
    )
    print(f"Exported: {out.resolve()}")

    if args.repo:
        from huggingface_hub import HfApi
        HfApi().upload_folder(
            folder_path=str(out), repo_id=args.repo, repo_type="model",
            commit_message="Upload NOVA-LM checkpoint", private=args.private,
        )
        print(f"Uploaded: https://huggingface.co/{args.repo}")


if __name__ == "__main__":
    main()
