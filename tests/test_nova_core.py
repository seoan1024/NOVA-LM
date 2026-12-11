"""Numerical equivalence, stability, batching, security, and HF export tests for NOVA-LM."""

import io
import json
import shutil
import sys
import tempfile
from pathlib import Path

import pytest
import torch
import torch.nn.functional as F

# Make direct execution work from the tests directory and from IDE runners.
PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from nova.layers import (
    NovaLayer,
    NovaLM,
    _jit_build_and_scan,
    _jit_chunk_scan,
    _rot2,
)
from nova import data_pipeline
from nova.data_pipeline import (
    SPECIAL_TOKENS,
)
from nova.trainer import build_parser, make_bucket_batches
from nova.config import (
    ATTN_EVERY,
    ATTN_HEADS,
    CAVITY_BOUNCES,
    D_MODEL,
    FFN_HIDDEN,
    N_LAYERS,
    SCATTER_DIM,
    SCATTER_HEADS,
    SEQ_LEN,
    VOCAB_SIZE,
)


def _prepare_scatter_inputs(layer: NovaLayer, x: torch.Tensor):
    B, T, _ = x.shape
    H, d, m = layer.H, layer.d, layer.m
    basis_p = layer.proj_basis(x).view(B, T, H, d, m).float()
    sc = layer.proj_sc(x).view(B, T, H, 11).float()
    Q_m = layer._orthonormalize_rank2(basis_p)

    phi = sc[..., :4]
    U1, U2, V1, V2 = _rot2(phi[..., 0]), _rot2(phi[..., 1]), _rot2(phi[..., 2]), _rot2(phi[..., 3])
    th = sc[..., 4:6]
    s_th, c_th = torch.sin(th).unsqueeze(-2), torch.cos(th).unsqueeze(-2)
    damp = 0.80 * torch.sigmoid(sc[..., 6:10])
    d_top, d_bot = damp[..., :2, None], damp[..., 2:, None]

    Rp = d_top * ((U1 * s_th) @ V1)
    Tm = d_top * ((U1 * c_th) @ V2)
    Tp = d_bot * ((U2 * c_th) @ V1)
    Rm = -d_bot * ((U2 * s_th) @ V2)
    alpha = layer.alpha_cap.float() * torch.sigmoid(sc[..., 10]).view(B, T, H, 1, 1)
    return Q_m, Rp, Tm, Tp, Rm, alpha


def test_parallel_vs_sequential_equivalence():
    torch.manual_seed(42)
    layer = NovaLayer().eval()
    for T in (16, 64, 128, 512, 1024):
        x = torch.randn(2, T, layer.d_model)
        with torch.no_grad():
            Q_m, Rp, Tm, Tp, Rm, alpha = _prepare_scatter_inputs(layer, x)
            M_par = _jit_build_and_scan(Q_m, Rp, Tm, Tp, Rm, alpha)
            M_seq, M_last = layer._sequential_woodbury(Q_m, Rp, Tm, Tp, Rm, alpha, None)

        diff = (M_par - M_seq).abs()
        max_err = diff.max().item()
        mean_err = diff.mean().item()
        rel_err = (diff.norm() / (M_seq.norm() + 1e-12)).item()
        last_err = (M_par[:, -1] - M_last).abs().max().item()
        print(
            f"[T={T:3d}] max_err={max_err:.3e}, mean_err={mean_err:.3e}, "
            f"rel_err={rel_err:.3e}, last_err={last_err:.3e}"
        )
        assert torch.isfinite(M_par).all(), f"Non-finite M_par at T={T}"
        assert torch.isfinite(M_seq).all(), f"Non-finite M_seq at T={T}"
        assert max_err < 1e-3, f"Parallel vs Sequential mismatch too large at T={T}: {max_err}"


def test_layer_forward_parallel_vs_step_by_step():
    torch.manual_seed(7)
    layer = NovaLayer().eval()
    x = torch.randn(1, 32, layer.d_model)
    with torch.no_grad():
        y_par, st_par = layer(x, state=None)
        st = None
        ys = []
        for t in range(x.size(1)):
            yt, st = layer(x[:, t : t + 1], state=st)
            ys.append(yt)
        y_seq = torch.cat(ys, dim=1)

    max_y_err = (y_par - y_seq).abs().max().item()
    max_st_err = (st_par - st).abs().max().item()
    print(f"[Layer full vs 1-by-1] max_y_err={max_y_err:.3e}, max_st_err={max_st_err:.3e}")
    assert max_y_err < 1e-3, f"Layer output mismatch: {max_y_err}"
    assert max_st_err < 1e-3, f"Layer final state mismatch: {max_st_err}"


def test_gradients_and_stability():
    torch.manual_seed(123)
    for attn_every in (2, 1):
        model = NovaLM(attn_every=attn_every).train()
        x = torch.randint(0, VOCAB_SIZE, (2, 64))
        logits, _ = model(x)
        loss = F.cross_entropy(logits[:, :-1].reshape(-1, logits.size(-1)), x[:, 1:].reshape(-1))
        assert torch.isfinite(loss), f"Non-finite loss for attn_every={attn_every}"
        loss.backward()

        zero_grad_params = []
        for name, p in model.named_parameters():
            assert p.grad is not None, f"Missing grad for {name}"
            assert torch.isfinite(p.grad).all(), f"Non-finite grad for {name}"
            if p.grad.abs().max().item() == 0.0:
                zero_grad_params.append(name)
        print(f"[Grad check attn_every={attn_every}] loss={loss.item():.4f}, zero_grad={len(zero_grad_params)}")
        assert not zero_grad_params, f"Zero gradients in: {zero_grad_params}"


def test_chunked_scan_training_equivalence_and_grad():
    torch.manual_seed(99)
    T = 135  # > SCAN_CHUNK_SIZE (64) with a non-power-of-2 remainder chunk
    layer = NovaLayer().train()
    x = torch.randn(1, T, layer.d_model, requires_grad=True)

    y_train, st_train = layer(x, state=None)
    loss = y_train.pow(2).mean()
    assert torch.isfinite(loss)
    loss.backward()
    assert x.grad is not None and torch.isfinite(x.grad).all()
    for name, p in layer.named_parameters():
        assert p.grad is not None and torch.isfinite(p.grad).all(), f"Bad grad for {name}"

    with torch.no_grad():
        layer.eval()
        y_eval, st_eval = layer(x.detach(), state=None)
    assert (y_train.detach() - y_eval).abs().max().item() < 1e-4
    assert (st_train.detach() - st_eval).abs().max().item() < 1e-4


def test_500m_scale_and_compare_parity():
    assert SEQ_LEN == 1024
    for attn_every in (ATTN_EVERY, 1):
        model = NovaLM(attn_every=attn_every)
        n_params = sum(p.numel() for p in model.parameters())
        assert f"{n_params / 1e6:.2f}M" == "500.00M", f"Unexpected param count for attn_every={attn_every}: {n_params}"
        assert all(blk.use_checkpoint for blk in model.blocks)


def test_batching_and_secure_checkpoint():
    items = [
        (torch.arange(20, dtype=torch.int32), torch.ones(20, dtype=torch.float16))
        for _ in range(5)
    ]
    batches = list(make_bucket_batches(items, pad_id=0, shuffle=False, batch_size=4))
    assert [b[0].size(0) for b in batches] == [4, 1], f"Unexpected batch sizes: {[b[0].size(0) for b in batches]}"

    small = list(make_bucket_batches(items[:2], pad_id=0, shuffle=False, batch_size=4))
    assert [b[0].size(0) for b in small] == [2], f"Unexpected small batch sizes: {[b[0].size(0) for b in small]}"

    buf = io.BytesIO()
    model = NovaLM()
    torch.save({"step": 1, "stage": "sft", "state_dict": model.state_dict()}, buf)
    buf.seek(0)
    ckpt = torch.load(buf, weights_only=True)
    assert ckpt["step"] == 1 and "state_dict" in ckpt
    print("[Batching & weights_only=True] OK")


def test_cli_parser_covers_options_and_rejects_invalid_values():
    parser = build_parser()
    args = parser.parse_args([
        "--stage", "sft",
        "--resume",
        "--retrain",
        "--init-checkpoint", "init.pt",
        "--checkpoint", "out.pt",
        "--pretrain-steps", "3",
        "--sft-steps", "4",
        "--batch-size", "2",
        "--grad-accum", "2",
        "--hf-repo", "org/model",
        "--private",
        "--steps", "5",
        "--temp", "0",
    ])
    assert args.stage == "sft"
    assert args.resume and args.retrain and args.private
    assert (args.pretrain_steps, args.sft_steps, args.batch_size, args.grad_accum, args.steps) == (3, 4, 2, 2, 5)
    assert args.temp == 0

    with pytest.raises(SystemExit):
        parser.parse_args(["--unknown-option"])
    with pytest.raises(SystemExit):
        parser.parse_args(["--steps", "0"])
    with pytest.raises(SystemExit):
        parser.parse_args(["--temp", "-1"])
    print("[CLI parser validation] OK")


def test_tokenizer_uses_bounded_representative_corpus(monkeypatch, tmp_path):
    """Tokenizer training must not iterate over the full training corpus."""
    captured = {}

    class FakeTokenizer:
        def __init__(self, *_args, **_kwargs):
            self.pre_tokenizer = None
            self.decoder = None

        def train_from_iterator(self, iterator, trainer):
            captured["texts"] = list(iterator)
            captured["trainer"] = trainer

        def save(self, path):
            Path(path).write_text("bounded-test", encoding="utf-8")

    monkeypatch.setattr(data_pipeline, "Tokenizer", FakeTokenizer)
    monkeypatch.setattr(data_pipeline, "TOKENIZER_MAX_TEXTS", 3)
    monkeypatch.setattr(data_pipeline, "TOKENIZER_MAX_CHARS", 5)
    monkeypatch.setattr(data_pipeline, "TOK_PATH", str(tmp_path / "tokenizer.json"))

    dialogues = [[("assistant", "0123456789")], [
        ("assistant", "abcdefghij"),
    ], [
        ("assistant", "uvwxyz1234"),
    ], [
        ("assistant", "this fourth text must not be consumed"),
    ]]
    tokenizer = data_pipeline.build_bpe(dialogues)

    assert isinstance(tokenizer, FakeTokenizer)
    assert captured["texts"] == ["01234", "abcde", "uvwxy"]
    assert len(captured["texts"]) == 3
    assert all(len(text) <= 5 for text in captured["texts"])
    assert (tmp_path / "tokenizer.json").read_text(encoding="utf-8") == "bounded-test"
    print("[Bounded tokenizer corpus] OK")


def test_huggingface_automodel_and_attention_mask(tmp_path, monkeypatch):
    local_hf_root = Path.cwd() / ".hf-test-cache"
    shutil.rmtree(local_hf_root, ignore_errors=True)
    monkeypatch.setenv("HF_HOME", str(local_hf_root / "home"))
    monkeypatch.setenv("HF_MODULES_CACHE", str(local_hf_root / "modules"))
    monkeypatch.setenv("TRANSFORMERS_CACHE", str(local_hf_root / "transformers"))
    from tokenizers import Tokenizer, models, pre_tokenizers, trainers
    from transformers import AutoConfig, AutoModelForCausalLM, AutoTokenizer
    import transformers.dynamic_module_utils as dynamic_module_utils

    local_modules_cache = local_hf_root / "modules"
    local_modules_cache.mkdir(parents=True, exist_ok=True)
    monkeypatch.setattr(dynamic_module_utils, "HF_MODULES_CACHE", str(local_modules_cache))

    tmp = Path(tempfile.mkdtemp(dir=tmp_path))
    try:
        tok = Tokenizer(models.BPE(unk_token="<|unk|>"))
        tok.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
        tok.train_from_iterator(
            ["안녕하세요 한국어 테스트 문장입니다. NOVA-LM 모델 테스트!"] * 5,
            trainers.BpeTrainer(vocab_size=128, special_tokens=SPECIAL_TOKENS),
        )
        tok.save(str(tmp / "tokenizer.json"))
        (tmp / "special_tokens_map.json").write_text(json.dumps({
            "eos_token": "<|end|>",
            "pad_token": "<|pad|>",
            "unk_token": "<|unk|>",
            "additional_special_tokens": ["<|system|>", "<|user|>", "<|assistant|>"],
        }), encoding="utf-8")
        (tmp / "tokenizer_config.json").write_text(json.dumps({
            "tokenizer_class": "PreTrainedTokenizerFast",
            "model_max_length": SEQ_LEN,
            "eos_token": "<|end|>",
            "pad_token": "<|pad|>",
            "unk_token": "<|unk|>",
            "additional_special_tokens": ["<|system|>", "<|user|>", "<|assistant|>"],
        }), encoding="utf-8")

        vocab_size = tok.get_vocab_size()
        model = NovaLM(vocab_size=vocab_size)
        torch.save(model.state_dict(), tmp / "pytorch_model.bin")
        shutil.copyfile("deploy/configuration_nova.py", tmp / "configuration_nova.py")
        shutil.copyfile("deploy/modeling_nova.py", tmp / "modeling_nova.py")
        (tmp / "config.json").write_text(json.dumps({
            "model_type": "nova",
            "architectures": ["NovaForCausalLM"],
            "auto_map": {
                "AutoConfig": "configuration_nova.NovaConfig",
                "AutoModelForCausalLM": "modeling_nova.NovaForCausalLM",
            },
            "vocab_size": vocab_size,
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
        }), encoding="utf-8")

        hf_cfg = AutoConfig.from_pretrained(str(tmp), trust_remote_code=True)
        hf_tok = AutoTokenizer.from_pretrained(str(tmp))
        hf_tok.padding_side = "left"
        hf_mod = AutoModelForCausalLM.from_pretrained(str(tmp), trust_remote_code=True)
        hf_mod.eval()

        assert len(hf_tok) == hf_cfg.vocab_size == hf_mod.get_input_embeddings().weight.shape[0]
        assert hf_tok.pad_token_id == hf_cfg.pad_token_id == 0
        assert hf_tok.eos_token_id == hf_cfg.eos_token_id == 4

        # Verify padded batch forward + generate with attention_mask
        enc = hf_tok(["안녕하세요", "안녕하세요 한국어 테스트 문장입니다"], return_tensors="pt", padding=True)
        assert (enc["attention_mask"] == 0).any(), "Expected padding in batch"
        with torch.no_grad():
            out = hf_mod(**enc, use_cache=True)
            assert torch.isfinite(out.logits).all()
            gen = hf_mod.generate(**enc, max_new_tokens=4, do_sample=False)
            assert gen.shape[0] == 2 and gen.shape[1] == enc["input_ids"].shape[1] + 4
        print(f"[HuggingFace AutoModel/AutoTokenizer/Generate] OK (shape={tuple(gen.shape)})")
    finally:
        shutil.rmtree(tmp, ignore_errors=True)
        shutil.rmtree(local_hf_root, ignore_errors=True)


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-q"]))
