"""Hugging Face AutoModelForCausalLM wrapper for NOVA-LM."""

import math
from typing import Any, List, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import GenerationMixin, PreTrainedModel
from transformers.modeling_outputs import CausalLMOutputWithPast

from .configuration_nova import NovaConfig


class _CompatRMSNorm(nn.Module):
    def __init__(self, dim: int, eps: float = 1e-6):
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        rms = torch.rsqrt(x.pow(2).mean(dim=-1, keepdim=True) + self.eps)
        return x * rms * self.weight


RMSNorm = getattr(nn, "RMSNorm", _CompatRMSNorm)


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


class NovaLayer(nn.Module):
    def __init__(self, config: NovaConfig):
        super().__init__()
        self.d_model = config.hidden_size
        self.s_dim = config.scatter_dim
        self.H = config.scatter_heads
        self.d = config.scatter_dim // config.scatter_heads
        self.m = 2
        self.cavity_bounces = config.cavity_bounces

        self.proj_basis = nn.Linear(self.d_model, self.H * self.d * self.m, bias=False)
        self.proj_sc = nn.Linear(self.d_model, self.H * 11, bias=True)
        self.proj_q = nn.Linear(self.d_model, self.s_dim, bias=False)
        self.proj_gamma = nn.Linear(self.d_model, self.s_dim, bias=True)
        self.proj_gate = nn.Linear(self.d_model, self.s_dim, bias=False)
        self.head_norm = RMSNorm(self.d)
        self.out_proj = nn.Linear(self.s_dim, self.d_model, bias=False)

        anchor_count = max(1, self.H // 4)
        alpha_cap = torch.cat([
            torch.full((anchor_count,), 0.9996),
            torch.full((self.H - anchor_count,), 0.993),
        ]).view(1, 1, self.H, 1, 1)
        self.register_buffer("alpha_cap", alpha_cap)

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

    def forward(
        self,
        x: torch.Tensor,
        state: Optional[torch.Tensor] = None,
        pos_offset: int = 0,
        attention_mask: Optional[torch.Tensor] = None,
    ):
        B, T, _ = x.shape
        H, d, m = self.H, self.d, self.m
        in_dtype = x.dtype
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

        if attention_mask is not None:
            tok_mask = attention_mask[:, -T:].to(scan_dtype).view(B, T, 1, 1, 1)
            if (tok_mask == 0).any():
                I2 = torch.eye(m, device=x.device, dtype=scan_dtype).view(1, 1, 1, m, m)
                Rp = Rp * tok_mask
                Rm = Rm * tok_mask
                Tm = Tm * tok_mask + I2 * (1.0 - tok_mask)
                Tp = Tp * tok_mask + I2 * (1.0 - tok_mask)
                alpha = alpha * tok_mask + (1.0 - tok_mask)
                qf = qf * tok_mask

        if state is None and T > 1:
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


class FastCausalAttention(nn.Module):
    def __init__(self, config: NovaConfig):
        super().__init__()
        self.H = config.num_attention_heads
        self.d = config.hidden_size // config.num_attention_heads
        self.window_size = config.max_position_embeddings
        self.qkv = nn.Linear(config.hidden_size, 3 * config.hidden_size, bias=False)
        self.q_norm = RMSNorm(self.d)
        self.k_norm = RMSNorm(self.d)
        self.out_proj = nn.Linear(config.hidden_size, config.hidden_size, bias=False)

    def forward(
        self,
        x: torch.Tensor,
        state: Optional[Tuple[torch.Tensor, torch.Tensor]] = None,
        pos_offset: int = 0,
        attention_mask: Optional[torch.Tensor] = None,
    ):
        B, T, C = x.shape
        qkv = self.qkv(x).view(B, T, 3, self.H, self.d).permute(2, 0, 3, 1, 4)
        q = _apply_rope(self.q_norm(qkv[0]), pos_offset)
        k = _apply_rope(self.k_norm(qkv[1]), pos_offset)
        v = qkv[2]

        if state is None:
            if attention_mask is not None and (attention_mask[:, :T] == 0).any():
                pad_k = attention_mask[:, :T].bool()[:, None, None, :]
                causal = torch.tril(torch.ones(T, T, device=x.device, dtype=torch.bool))[None, None, :, :]
                eye = torch.eye(T, device=x.device, dtype=torch.bool)[None, None, :, :]
                attn_mask = (causal & pad_k) | (eye & ~pad_k.transpose(-1, -2))
                out = F.scaled_dot_product_attention(q, k, v, attn_mask=attn_mask)
            else:
                out = F.scaled_dot_product_attention(q, k, v, is_causal=True)
            out = out.transpose(1, 2).contiguous().view(B, T, C)
            new_cache = (k[:, :, -self.window_size:], v[:, :, -self.window_size:])
            return self.out_proj(out), new_cache

        k_past, v_past = state
        L_past = k_past.shape[2]
        k_all, v_all = torch.cat([k_past, k], dim=2), torch.cat([v_past, v], dim=2)
        L_tot = k_all.shape[2]

        has_pad = attention_mask is not None and (attention_mask[:, -L_tot:] == 0).any()
        if T == 1 and L_tot <= self.window_size and not has_pad:
            out = F.scaled_dot_product_attention(q, k_all, v_all, is_causal=False)
        else:
            q_idx = (L_past + torch.arange(T, device=x.device))[:, None]
            k_idx = torch.arange(L_tot, device=x.device)[None, :]
            dist = q_idx - k_idx
            mask = ((dist >= 0) & (dist < self.window_size))[None, None, :, :]
            if has_pad:
                pad_k = attention_mask[:, -L_tot:].bool()[:, None, None, :]
                mask = mask & pad_k
                # Ensure no query row is completely masked out (avoids NaN softmax).
                row_empty = ~mask.any(dim=-1, keepdim=True)
                if row_empty.any():
                    fallback = torch.zeros_like(mask)
                    fallback[..., -1] = True
                    mask = torch.where(row_empty, fallback, mask)
            out = F.scaled_dot_product_attention(q, k_all, v_all, attn_mask=mask)

        out = out.transpose(1, 2).contiguous().view(B, T, C)
        new_cache = (k_all[:, :, -self.window_size:], v_all[:, :, -self.window_size:])
        return self.out_proj(out), new_cache


class SwiGLUFFN(nn.Module):
    def __init__(self, config: NovaConfig):
        super().__init__()
        self.w12 = nn.Linear(config.hidden_size, config.intermediate_size * 2, bias=False)
        self.w3 = nn.Linear(config.intermediate_size, config.hidden_size, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        a, b = self.w12(x).chunk(2, dim=-1)
        return self.w3(F.silu(a) * b)


class NovaBlock(nn.Module):
    def __init__(self, config: NovaConfig, use_attn: bool):
        super().__init__()
        self.norm1 = RMSNorm(config.hidden_size)
        self.norm2 = RMSNorm(config.hidden_size)
        self.mixer = FastCausalAttention(config) if use_attn else NovaLayer(config)
        self.ffn = SwiGLUFFN(config)

    def forward(
        self,
        x: torch.Tensor,
        state: Any = None,
        pos_offset: int = 0,
        attention_mask: Optional[torch.Tensor] = None,
    ):
        h, next_state = self.mixer(
            self.norm1(x),
            state=state,
            pos_offset=pos_offset,
            attention_mask=attention_mask,
        )
        x = x + h
        x = x + self.ffn(self.norm2(x))
        return x, next_state


class NovaForCausalLM(PreTrainedModel, GenerationMixin):
    config_class = NovaConfig
    _tied_weights_keys = {"lm_head.weight": "tok_emb.weight"}

    def __init__(self, config: NovaConfig):
        super().__init__(config)
        self.tok_emb = nn.Embedding(config.vocab_size, config.hidden_size)
        self.blocks = nn.ModuleList([
            NovaBlock(config, use_attn=((i + 1) % config.attn_every == 0))
            for i in range(config.num_hidden_layers)
        ])
        self.final_norm = RMSNorm(config.hidden_size)
        self.lm_head = nn.Linear(config.hidden_size, config.vocab_size, bias=False)
        self.lm_head.weight = self.tok_emb.weight
        self.post_init()

    def get_input_embeddings(self):
        return self.tok_emb

    def set_input_embeddings(self, value):
        self.tok_emb = value

    def get_output_embeddings(self):
        return self.lm_head

    def set_output_embeddings(self, new_embeddings):
        self.lm_head = new_embeddings

    def prepare_inputs_for_generation(
        self,
        input_ids: torch.Tensor,
        past_key_values=None,
        attention_mask: Optional[torch.Tensor] = None,
        **kwargs,
    ):
        has_state = (
            (isinstance(past_key_values, tuple) and len(past_key_values) == 2)
            or getattr(past_key_values, "_nova_state", None) is not None
        )
        if has_state:
            input_ids = input_ids[:, -1:]
        return {
            "input_ids": input_ids,
            "attention_mask": attention_mask,
            "past_key_values": past_key_values,
            "use_cache": kwargs.get("use_cache", True),
        }

    def forward(
        self,
        input_ids: torch.Tensor,
        attention_mask: Optional[torch.Tensor] = None,
        labels: Optional[torch.Tensor] = None,
        past_key_values: Optional[Any] = None,
        use_cache: Optional[bool] = None,
        **kwargs,
    ) -> CausalLMOutputWithPast:
        B, T = input_ids.shape
        x = self.tok_emb(input_ids)
        nova_state = (
            past_key_values
            if isinstance(past_key_values, tuple) and len(past_key_values) == 2
            else getattr(past_key_values, "_nova_state", None)
        )
        if nova_state is None:
            layer_states, pos_offset = [None] * len(self.blocks), 0
        else:
            layer_states, pos_offset = nova_state

        new_states = []
        for block, st in zip(self.blocks, layer_states):
            x, nst = block(x, state=st, pos_offset=pos_offset, attention_mask=attention_mask)
            new_states.append(nst)

        logits = self.lm_head(self.final_norm(x))
        loss = None
        if labels is not None:
            shift_logits = logits[:, :-1, :].contiguous()
            shift_labels = labels[:, 1:].contiguous()
            if attention_mask is not None:
                shift_mask = attention_mask[:, 1:].contiguous()
                shift_labels = shift_labels.masked_fill(shift_mask == 0, -100)
            loss = F.cross_entropy(
                shift_logits.view(-1, shift_logits.size(-1)),
                shift_labels.view(-1),
                ignore_index=-100,
            )

        updated_state = (new_states, pos_offset + T)
        if use_cache:
            if past_key_values is not None and not isinstance(past_key_values, tuple):
                past_key_values._nova_state = updated_state
                next_cache = past_key_values
            else:
                next_cache = updated_state
        else:
            next_cache = None
        return CausalLMOutputWithPast(loss=loss, logits=logits, past_key_values=next_cache)
