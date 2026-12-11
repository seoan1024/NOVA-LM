import math
import warnings
from typing import Optional, List, Tuple, Any

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint

warnings.filterwarnings("ignore", message=".*torch.jit.script.*")

from .config import (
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


class _CompatRMSNorm(nn.Module):
    def __init__(self, dim: int, eps: float = 1e-6):
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        rms = torch.rsqrt(x.pow(2).mean(dim=-1, keepdim=True) + self.eps)
        return x * rms * self.weight


RMSNorm = getattr(nn, "RMSNorm", _CompatRMSNorm)


def cuda_autocast(enabled: bool, dtype: torch.dtype):
    if hasattr(torch, "amp") and hasattr(torch.amp, "autocast"):
        return torch.amp.autocast("cuda", enabled=enabled, dtype=dtype)
    return torch.cuda.amp.autocast(enabled=enabled, dtype=dtype)


def make_grad_scaler(enabled: bool):
    if hasattr(torch, "amp") and hasattr(torch.amp, "GradScaler"):
        try:
            return torch.amp.GradScaler("cuda", enabled=enabled)
        except TypeError:
            return torch.amp.GradScaler(enabled=enabled)
    return torch.cuda.amp.GradScaler(enabled=enabled)


def configure_cuda_runtime() -> Tuple[torch.device, torch.dtype, bool]:
    """Configure CUDA runtime for lossless VRAM efficiency and return (device, amp_dtype, use_fp16_scaler)."""
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device.type == "cuda":
        torch.set_float32_matmul_precision("high")
        if hasattr(torch.backends, "cuda"):
            if hasattr(torch.backends.cuda, "enable_flash_sdp"):
                torch.backends.cuda.enable_flash_sdp(True)
            if hasattr(torch.backends.cuda, "enable_mem_efficient_sdp"):
                torch.backends.cuda.enable_mem_efficient_sdp(True)
        use_bf16 = torch.cuda.is_bf16_supported()
        amp_dtype = torch.bfloat16 if use_bf16 else torch.float16
        use_fp16_scaler = not use_bf16
    else:
        amp_dtype = torch.float32
        use_fp16_scaler = False
    return device, amp_dtype, use_fp16_scaler


# ---------------------------------------------------------------------
# C++ JIT 컴파일 초고속 NOVA 산란 레이어
# ---------------------------------------------------------------------
@torch.jit.script
def _jit_build_and_scan(
    Q_m: torch.Tensor,
    Rp: torch.Tensor,
    Tm: torch.Tensor,
    Tp: torch.Tensor,
    Rm: torch.Tensor,
    alpha: torch.Tensor,
) -> torch.Tensor:
    T = Q_m.size(1)
    d = Q_m.size(3)
    Id = torch.eye(d, device=Q_m.device, dtype=Q_m.dtype)
    QT = Q_m.transpose(-1, -2)

    P_orth = Id - torch.matmul(Q_m, QT)
    P11 = torch.matmul(Q_m, torch.matmul(Rp, QT))
    P12 = alpha * P_orth + torch.matmul(Q_m, torch.matmul(Tm, QT))
    P21 = alpha * P_orth + torch.matmul(Q_m, torch.matmul(Tp, QT))
    P22 = torch.matmul(Q_m, torch.matmul(Rm, QT))

    offset: int = 1
    while offset < T:
        A11 = P11[:, :-offset]
        A12 = P12[:, :-offset]
        A21 = P21[:, :-offset]
        A22 = P22[:, :-offset]
        B11 = P11[:, offset:]
        B12 = P12[:, offset:]
        B21 = P21[:, offset:]
        B22 = P22[:, offset:]

        I_minus_P = Id - torch.matmul(B11, A22)
        if offset * 2 >= T:
            K1 = torch.linalg.solve(I_minus_P, B12)
            C22 = B22 + torch.matmul(B21, torch.matmul(A22, K1))
            P22 = torch.cat([P22[:, :offset], C22], dim=1)
            break

        sol = torch.linalg.solve(I_minus_P, torch.cat([B12, B11], dim=-1))
        K1 = sol[..., :d]
        invB11 = sol[..., d:]

        C22 = B22 + torch.matmul(B21, torch.matmul(A22, K1))
        P22 = torch.cat([P22[:, :offset], C22], dim=1)

        inv_AB = Id + torch.matmul(A22, invB11)
        C11 = A11 + torch.matmul(A12, torch.matmul(invB11, A21))
        C12 = torch.matmul(A12, K1)
        C21 = torch.matmul(B21, torch.matmul(inv_AB, A21))

        P11 = torch.cat([P11[:, :offset], C11], dim=1)
        P12 = torch.cat([P12[:, :offset], C12], dim=1)
        P21 = torch.cat([P21[:, :offset], C21], dim=1)
        offset = offset * 2

    return P22


@torch.jit.script
def _jit_chunk_scan(
    Q_m: torch.Tensor,
    Rp: torch.Tensor,
    Tm: torch.Tensor,
    Tp: torch.Tensor,
    Rm: torch.Tensor,
    alpha: torch.Tensor,
    M_init: torch.Tensor,
) -> torch.Tensor:
    """Chunked Redheffer star-product associative scan starting from M_init.

    Computes all four prefix scattering blocks (P11, P12, P21, P22) within a
    chunk of length C and composes them with the incoming boundary state M_init.
    By associativity of the star product, concatenating chunks yields the exact
    same state trajectory as a full-sequence scan while bounding autograd memory.
    """
    T = Q_m.size(1)
    d = Q_m.size(3)
    Id = torch.eye(d, device=Q_m.device, dtype=Q_m.dtype)
    QT = Q_m.transpose(-1, -2)

    P_orth = Id - torch.matmul(Q_m, QT)
    P11 = torch.matmul(Q_m, torch.matmul(Rp, QT))
    P12 = alpha * P_orth + torch.matmul(Q_m, torch.matmul(Tm, QT))
    P21 = alpha * P_orth + torch.matmul(Q_m, torch.matmul(Tp, QT))
    P22 = torch.matmul(Q_m, torch.matmul(Rm, QT))

    offset: int = 1
    while offset < T:
        A11 = P11[:, :-offset]
        A12 = P12[:, :-offset]
        A21 = P21[:, :-offset]
        A22 = P22[:, :-offset]
        B11 = P11[:, offset:]
        B12 = P12[:, offset:]
        B21 = P21[:, offset:]
        B22 = P22[:, offset:]

        I_minus_P = Id - torch.matmul(B11, A22)
        sol = torch.linalg.solve(I_minus_P, torch.cat([B12, B11], dim=-1))
        K1 = sol[..., :d]
        invB11 = sol[..., d:]

        C22 = B22 + torch.matmul(B21, torch.matmul(A22, K1))
        P22 = torch.cat([P22[:, :offset], C22], dim=1)

        inv_AB = Id + torch.matmul(A22, invB11)
        C11 = A11 + torch.matmul(A12, torch.matmul(invB11, A21))
        C12 = torch.matmul(A12, K1)
        C21 = torch.matmul(B21, torch.matmul(inv_AB, A21))

        P11 = torch.cat([P11[:, :offset], C11], dim=1)
        P12 = torch.cat([P12[:, :offset], C12], dim=1)
        P21 = torch.cat([P21[:, :offset], C21], dim=1)
        offset = offset * 2

    M0 = M_init.unsqueeze(1)
    K0 = torch.linalg.solve(Id - torch.matmul(P11, M0), P12)
    return P22 + torch.matmul(P21, torch.matmul(M0, K0))


def _rot2(phi: torch.Tensor) -> torch.Tensor:
    c, s = torch.cos(phi), torch.sin(phi)
    return torch.stack([
        torch.stack([c, -s], dim=-1),
        torch.stack([s, c], dim=-1),
    ], dim=-2)


def _inv_2x2(M: torch.Tensor) -> torch.Tensor:
    a, b, c, d = M[..., 0, 0], M[..., 0, 1], M[..., 1, 0], M[..., 1, 1]
    det = a * d - b * c
    det_safe = torch.where(det.abs() < 1e-6, torch.sign(det + 1e-12) * 1e-6, det)
    inv_det = 1.0 / det_safe
    return torch.stack([
        torch.stack([d * inv_det, -b * inv_det], dim=-1),
        torch.stack([-c * inv_det, a * inv_det], dim=-1),
    ], dim=-2)


class NovaLayer(nn.Module):
    """Optical-cavity Redheffer scattering layer with 3-bounce Neumann refinement.

    Models each token as a passive 2-port scattering element parameterized by a
    rank-2 orthonormal basis Q_m, SO(2) rotations, and bounded damping/decay.
    Uses associative chunked parallel scan during training and O(1)-state
    rank-2 Woodbury updates during autoregressive decoding, followed by a
    K-bounce truncated Neumann series y = sum_{k=0}^K (M * diag(g))^k y0.
    """

    SCAN_CHUNK_SIZE = 64

    def __init__(
        self,
        d_model: int = D_MODEL,
        scatter_dim: int = SCATTER_DIM,
        scatter_heads: int = SCATTER_HEADS,
        cavity_bounces: int = CAVITY_BOUNCES,
    ):
        super().__init__()
        self.d_model = d_model
        self.s_dim = scatter_dim
        self.H = scatter_heads
        self.d = scatter_dim // scatter_heads
        self.m = 2
        self.cavity_bounces = cavity_bounces

        self.proj_basis = nn.Linear(d_model, self.H * self.d * self.m, bias=False)
        self.proj_sc = nn.Linear(d_model, self.H * 11, bias=True)
        self.proj_q = nn.Linear(d_model, self.s_dim, bias=False)
        self.proj_gamma = nn.Linear(d_model, self.s_dim, bias=True)
        self.proj_gate = nn.Linear(d_model, self.s_dim, bias=False)
        self.head_norm = RMSNorm(self.d)
        self.out_proj = nn.Linear(self.s_dim, d_model, bias=False)

        anchor_count = max(1, self.H // 4)
        alpha_cap = torch.cat([
            torch.full((anchor_count,), 0.9996),
            torch.full((self.H - anchor_count,), 0.993),
        ]).view(1, 1, self.H, 1, 1)
        self.register_buffer("alpha_cap", alpha_cap)
        self.reset_scatter_params()

    def reset_scatter_params(self):
        with torch.no_grad():
            b = self.proj_sc.bias.view(self.H, 11)
            b[:, :4].zero_()
            b[:, 4:6].fill_(0.6)
            b[:, 6:10].fill_(1.6)
            b[:, 10].fill_(3.5)
        nn.init.constant_(self.proj_gamma.bias, 0.0)

    def _orthonormalize_rank2(self, vecs: torch.Tensor) -> torch.Tensor:
        v0 = vecs[..., 0]
        v0 = v0 * torch.rsqrt((v0 * v0).sum(dim=-1, keepdim=True) + 1e-6)
        v1 = vecs[..., 1]
        v1 = v1 - (v0 * v1).sum(dim=-1, keepdim=True) * v0
        v1 = v1 * torch.rsqrt((v1 * v1).sum(dim=-1, keepdim=True) + 1e-6)
        return torch.stack([v0, v1], dim=-1)

    def _sequential_woodbury(self, Q_m, Rp, Tm, Tp, Rm, alpha, M_init, keep_all: bool = True):
        B, T, H, d, m = Q_m.shape
        device, dtype = Q_m.device, Q_m.dtype
        M = torch.zeros(B, H, d, d, device=device, dtype=dtype) if M_init is None else M_init
        I2 = torch.eye(m, device=device, dtype=dtype)
        # During token-by-token decoding only the final state is needed. Avoid
        # building and stacking a per-token history in that path.
        Ms = [] if keep_all else None
        for t in range(T):
            Qt = Q_m[:, t]
            QtT = Qt.transpose(-1, -2)
            alt = alpha[:, t]
            MQ = M @ Qt
            QTM = QtT @ M
            QTMQ = QtT @ MQ
            X = M + MQ @ (_inv_2x2(I2 - Rp[:, t] @ QTMQ) @ (Rp[:, t] @ QTM))
            Y_left = alt * X + Qt @ ((Tp[:, t] - alt * I2) @ (QtT @ X))
            M = (Qt @ Rm[:, t] @ QtT) + alt * Y_left + (Y_left @ Qt) @ ((Tm[:, t] - alt * I2) @ QtT)
            if keep_all:
                Ms.append(M)
        if keep_all:
            return torch.stack(Ms, dim=1), M
        return None, M

    def forward(self, x: torch.Tensor, state: Optional[torch.Tensor] = None, pos_offset: int = 0):
        B, T, _ = x.shape
        H, d, m = self.H, self.d, self.m
        in_dtype = x.dtype
        # Keep the associative scan in float32 so high-alpha decay caps (0.9996)
        # do not lose precision under bfloat16 rounding.
        scan_dtype = torch.float32

        basis_p = self.proj_basis(x).view(B, T, H, d, m).to(scan_dtype)
        sc = self.proj_sc(x).view(B, T, H, 11).to(scan_dtype)
        qf = self.proj_q(x).view(B, T, H, d, 1).to(scan_dtype)
        gt = (0.9 * torch.sigmoid(self.proj_gamma(x))).view(B, T, H, d, 1).to(scan_dtype)
        gate_p = self.proj_gate(x)

        Q_m = self._orthonormalize_rank2(basis_p)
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
        alpha = self.alpha_cap.to(scan_dtype) * torch.sigmoid(sc[..., 10]).view(B, T, H, 1, 1)

        if state is None and T > 1:
            if self.training and torch.is_grad_enabled() and T > self.SCAN_CHUNK_SIZE:
                # Associative chunked scan with per-chunk checkpointing keeps
                # intermediate scan memory O(C) instead of O(T log T) while
                # remaining mathematically equivalent to the full-sequence scan.
                M_init = torch.zeros(B, H, d, d, device=x.device, dtype=scan_dtype)
                chunks = []
                for start in range(0, T, self.SCAN_CHUNK_SIZE):
                    end = min(T, start + self.SCAN_CHUNK_SIZE)
                    mc = checkpoint(
                        _jit_chunk_scan,
                        Q_m[:, start:end],
                        Rp[:, start:end],
                        Tm[:, start:end],
                        Tp[:, start:end],
                        Rm[:, start:end],
                        alpha[:, start:end],
                        M_init,
                        use_reentrant=True,
                    )
                    chunks.append(mc)
                    M_init = mc[:, -1]
                M_all = torch.cat(chunks, dim=1)
                M_last = M_init
            else:
                M_all = _jit_build_and_scan(Q_m, Rp, Tm, Tp, Rm, alpha)
                M_last = M_all[:, -1]
        else:
            M_init = state.to(scan_dtype) if state is not None else None
            M_all, M_last = self._sequential_woodbury(
                Q_m, Rp, Tm, Tp, Rm, alpha, M_init, keep_all=(T != 1)
            )
            if M_all is None:
                M_all = M_last.unsqueeze(1)

        y0 = torch.matmul(M_all, qf)
        y = y0
        for _ in range(self.cavity_bounces):
            y = y0 + torch.matmul(M_all, gt * y)

        Y = self.head_norm(y.squeeze(-1).to(in_dtype)).reshape(B, T, self.s_dim)
        Y = Y * F.silu(gate_p)
        return self.out_proj(Y), M_last


# ---------------------------------------------------------------------
# QK-Norm Flash-SDPA 어텐션 + 500M NOVA-LM 모델
# ---------------------------------------------------------------------
def _apply_rope(x: torch.Tensor, pos_offset: int) -> torch.Tensor:
    _, _, T, d = x.shape
    half = d // 2
    inv_freq = 1.0 / (10000.0 ** (torch.arange(0, half, device=x.device, dtype=torch.float32) * 2.0 / d))
    pos = torch.arange(pos_offset, pos_offset + T, device=x.device, dtype=torch.float32)
    freqs = torch.outer(pos, inv_freq)
    cos = freqs.cos().to(x.dtype)[None, None, :, :]
    sin = freqs.sin().to(x.dtype)[None, None, :, :]
    x1, x2 = x[..., :half], x[..., half:]
    return torch.cat([x1 * cos - x2 * sin, x1 * sin + x2 * cos], dim=-1)


class FastCausalAttention(nn.Module):
    def __init__(
        self,
        d_model: int = D_MODEL,
        attn_heads: int = ATTN_HEADS,
        window_size: int = SEQ_LEN,
    ):
        super().__init__()
        self.H = attn_heads
        self.d = d_model // attn_heads
        self.window_size = window_size
        self.qkv = nn.Linear(d_model, 3 * d_model, bias=False)
        self.q_norm = RMSNorm(self.d)
        self.k_norm = RMSNorm(self.d)
        self.out_proj = nn.Linear(d_model, d_model, bias=False)

    def forward(self, x: torch.Tensor, state: Optional[Tuple[torch.Tensor, torch.Tensor]] = None, pos_offset: int = 0):
        B, T, C = x.shape
        qkv = self.qkv(x).view(B, T, 3, self.H, self.d).permute(2, 0, 3, 1, 4)
        q = _apply_rope(self.q_norm(qkv[0]), pos_offset)
        k = _apply_rope(self.k_norm(qkv[1]), pos_offset)
        v = qkv[2]

        if state is None:
            out = F.scaled_dot_product_attention(q, k, v, is_causal=True)
            out = out.transpose(1, 2).contiguous().view(B, T, C)
            new_cache = (k[:, :, -self.window_size:], v[:, :, -self.window_size:])
            return self.out_proj(out), new_cache

        if len(state) == 4:
            k_cache, v_cache, cache_len, cursor = state
            old_len = int(cache_len)
            if T == 1:
                k_cache[:, :, cursor:cursor + 1].copy_(k)
                v_cache[:, :, cursor:cursor + 1].copy_(v)
                k_cache[:, :, cursor + self.window_size:cursor + self.window_size + 1].copy_(k)
                v_cache[:, :, cursor + self.window_size:cursor + self.window_size + 1].copy_(v)
                new_len = min(old_len + 1, self.window_size)
                next_cursor = (cursor + 1) % self.window_size
                # A doubled ring buffer exposes the chronological window as a
                # view, so decoding does not concatenate or shift past KV.
                start = next_cursor if new_len == self.window_size else 0
                out = F.scaled_dot_product_attention(
                    q, k_cache[:, :, start:start + new_len],
                    v_cache[:, :, start:start + new_len], is_causal=False
                )
                out = out.transpose(1, 2).contiguous().view(B, T, C)
                return self.out_proj(out), (k_cache, v_cache, new_len, next_cursor)

            start = cursor if old_len == self.window_size else 0
            k_past = k_cache[:, :, start:start + old_len]
            v_past = v_cache[:, :, start:start + old_len]
            k_all, v_all = torch.cat([k_past, k], dim=2), torch.cat([v_past, v], dim=2)
            L_tot = k_all.shape[2]
            q_idx = (old_len + torch.arange(T, device=x.device))[:, None]
            k_idx = torch.arange(L_tot, device=x.device)[None, :]
            dist = q_idx - k_idx
            mask = (dist >= 0) & (dist < self.window_size)
            out = F.scaled_dot_product_attention(q, k_all, v_all, attn_mask=mask)
            out = out.transpose(1, 2).contiguous().view(B, T, C)
            cache_len = min(L_tot, self.window_size)
            if T >= self.window_size:
                # A prefill longer than the window is uncommon; compact it
                # once, then return to allocation-free ring writes per token.
                k_kept, v_kept = k[:, :, -self.window_size:], v[:, :, -self.window_size:]
                k_cache[:, :, :self.window_size].copy_(k_kept)
                v_cache[:, :, :self.window_size].copy_(v_kept)
                k_cache[:, :, self.window_size:].copy_(k_kept)
                v_cache[:, :, self.window_size:].copy_(v_kept)
                cursor = 0
            else:
                positions = (cursor + torch.arange(T, device=x.device)) % self.window_size
                k_cache.index_copy_(2, positions, k)
                v_cache.index_copy_(2, positions, v)
                k_cache.index_copy_(2, positions + self.window_size, k)
                v_cache.index_copy_(2, positions + self.window_size, v)
                cursor = int((cursor + T) % self.window_size)
            return self.out_proj(out), (k_cache, v_cache, cache_len, cursor)

        k_past, v_past = state
        L_past = k_past.shape[2]
        k_all, v_all = torch.cat([k_past, k], dim=2), torch.cat([v_past, v], dim=2)
        L_tot = k_all.shape[2]

        if T == 1 and L_tot <= self.window_size:
            out = F.scaled_dot_product_attention(q, k_all, v_all, is_causal=False)
        else:
            q_idx = (L_past + torch.arange(T, device=x.device))[:, None]
            k_idx = torch.arange(L_tot, device=x.device)[None, :]
            dist = q_idx - k_idx
            mask = (dist >= 0) & (dist < self.window_size)
            out = F.scaled_dot_product_attention(q, k_all, v_all, attn_mask=mask)

        out = out.transpose(1, 2).contiguous().view(B, T, C)
        new_cache = (k_all[:, :, -self.window_size:], v_all[:, :, -self.window_size:])
        return self.out_proj(out), new_cache


class SwiGLUFFN(nn.Module):
    def __init__(self, d_model: int = D_MODEL, ffn_hidden: int = FFN_HIDDEN):
        super().__init__()
        self.w12 = nn.Linear(d_model, ffn_hidden * 2, bias=False)
        self.w3 = nn.Linear(ffn_hidden, d_model, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        a, b = self.w12(x).chunk(2, dim=-1)
        return self.w3(F.silu(a) * b)


class NovaBlock(nn.Module):
    def __init__(
        self,
        use_attn: bool,
        d_model: int = D_MODEL,
        attn_heads: int = ATTN_HEADS,
        scatter_dim: int = SCATTER_DIM,
        scatter_heads: int = SCATTER_HEADS,
        ffn_hidden: int = FFN_HIDDEN,
        cavity_bounces: int = CAVITY_BOUNCES,
        window_size: int = SEQ_LEN,
    ):
        super().__init__()
        self.norm1 = RMSNorm(d_model)
        self.norm2 = RMSNorm(d_model)
        self.mixer = (
            FastCausalAttention(d_model=d_model, attn_heads=attn_heads, window_size=window_size)
            if use_attn
            else NovaLayer(
                d_model=d_model,
                scatter_dim=scatter_dim,
                scatter_heads=scatter_heads,
                cavity_bounces=cavity_bounces,
            )
        )
        self.ffn = SwiGLUFFN(d_model=d_model, ffn_hidden=ffn_hidden)
        self.use_checkpoint = True

    def _forward_train(self, x: torch.Tensor) -> torch.Tensor:
        h, _ = self.mixer(self.norm1(x), state=None, pos_offset=0)
        x = x + h
        x = x + self.ffn(self.norm2(x))
        return x

    def forward(self, x: torch.Tensor, state: Any = None, pos_offset: int = 0):
        if (self.use_checkpoint and isinstance(self.mixer, FastCausalAttention)
                and self.training and torch.is_grad_enabled() and state is None):
            # The NOVA scan uses a scripted tensor program and runs under AMP.
            # Non-reentrant checkpointing's saved-tensor hooks can observe a
            # different tensor sequence during recomputation for this path.
            # Reentrant checkpointing recomputes the complete block and avoids
            # that metadata mismatch while retaining activation-memory savings.
            return checkpoint(self._forward_train, x, use_reentrant=True), None
        h, next_state = self.mixer(self.norm1(x), state=state, pos_offset=pos_offset)
        x = x + h
        x = x + self.ffn(self.norm2(x))
        return x, next_state


class NovaLM(nn.Module):
    def __init__(
        self,
        vocab_size: int = VOCAB_SIZE,
        d_model: int = D_MODEL,
        n_layers: int = N_LAYERS,
        attn_heads: int = ATTN_HEADS,
        scatter_dim: int = SCATTER_DIM,
        scatter_heads: int = SCATTER_HEADS,
        attn_every: int = ATTN_EVERY,
        ffn_hidden: int = FFN_HIDDEN,
        cavity_bounces: int = CAVITY_BOUNCES,
        seq_len: int = SEQ_LEN,
    ):
        super().__init__()
        self.tok_emb = nn.Embedding(vocab_size, d_model)
        self.blocks = nn.ModuleList([
            NovaBlock(
                use_attn=((i + 1) % attn_every == 0),
                d_model=d_model,
                attn_heads=attn_heads,
                scatter_dim=scatter_dim,
                scatter_heads=scatter_heads,
                ffn_hidden=ffn_hidden,
                cavity_bounces=cavity_bounces,
                window_size=seq_len,
            )
            for i in range(n_layers)
        ])
        self.final_norm = RMSNorm(d_model)
        self.lm_head = nn.Linear(d_model, vocab_size, bias=False)
        self.lm_head.weight = self.tok_emb.weight

        self.apply(self._init_weights)
        res_std = 0.02 / math.sqrt(2.0 * n_layers)
        for blk in self.blocks:
            nn.init.normal_(blk.mixer.out_proj.weight, mean=0.0, std=res_std)
            nn.init.normal_(blk.ffn.w3.weight, mean=0.0, std=res_std)
            if isinstance(blk.mixer, NovaLayer):
                blk.mixer.reset_scatter_params()

    def _init_weights(self, module: nn.Module):
        if isinstance(module, nn.Linear):
            nn.init.normal_(module.weight, mean=0.0, std=0.02)
            if module.bias is not None:
                nn.init.zeros_(module.bias)
        elif isinstance(module, nn.Embedding):
            nn.init.normal_(module.weight, mean=0.0, std=0.02)

    def forward(
        self,
        input_ids: torch.Tensor,
        state: Optional[Tuple[List[Any], int]] = None,
        logits_to_keep: Optional[int] = None,
    ):
        B, T = input_ids.shape
        x = self.tok_emb(input_ids)
        if state is None:
            layer_states, pos_offset = [None] * len(self.blocks), 0
        else:
            layer_states, pos_offset = state

        new_states = []
        for block, st in zip(self.blocks, layer_states):
            x, nst = block(x, state=st, pos_offset=pos_offset)
            new_states.append(nst)
        if logits_to_keep is not None:
            x = x[:, -logits_to_keep:] if logits_to_keep > 0 else x[:, :0]
        return self.lm_head(self.final_norm(x)), (new_states, pos_offset + T)


# Compatibility aliases
NOVALayer = NovaLayer
NOVABlock = NovaBlock
NOVALM = NovaLM


