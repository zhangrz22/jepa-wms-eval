"""Exact, training-free accelerated VisionTransformerAdaLN & unroll for frozen JEPA-WM (opt-in).

Mathematically equivalent (within half-precision rounding) to upstream VisionTransformerAdaLN + EncPredWM.unroll:
  1. Precomputed FP32 3D RoPE (cos, sin) buffers (matching upstream .repeat(1, 2) + adjacent swap,
     eliminating 1,080 redundant trig recomputations per GC_Agent.act).
  2. Exact head_dim zero-padding (e.g., 25 -> 32) + mask-free block-causal split SDPA with explicit
     scale = head_dim**-0.5, unlocking SM120 FlashAttention / cuDNN Attention.
  3. Broadcast adaLN_modulation [B, T_w, 1, D] over [B, T_w, P, D] instead of repeat_interleave(P).
  4. B=1 initial predictor_embed at h=0, embedded token reuse across h>=2, differentiable h=0->h=1
     post-RoPE (K0, V0) KV-cache, and last-layer f0 skip (K0, V0 only for f0; full path on f1 only).
  5. Minimal-history sliding window + optional final-frame output (when sum_all_diffs=False).
"""
from typing import List, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F
from tensordict.tensordict import TensorDict
from torch.nn.attention import SDPBackend, sdpa_kernel

FAST_SDPA_BACKENDS = [
    SDPBackend.FLASH_ATTENTION,
    SDPBackend.CUDNN_ATTENTION,
    SDPBackend.EFFICIENT_ATTENTION,
    SDPBackend.MATH,
]


def _build_frame_rope_tables(
    frame_idx: int,
    grid_h: int,
    grid_w: int,
    d_dim: int,
    h_dim: int,
    w_dim: int,
    grid_size: int,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Precompute exact FP32 (cos, sin) tables [1, 1, H*W, d_dim+h_dim+w_dim] for one frame."""
    P = grid_h * grid_w
    ids = torch.arange(P, dtype=torch.float32) + float(frame_idx * P)
    frame_ids = torch.floor(ids / float(P))
    rem = ids - float(P) * frame_ids
    height_ids = torch.floor(rem / float(grid_w))
    width_ids = rem - float(grid_w) * height_ids

    d_pos = frame_ids
    h_pos = height_ids * (float(grid_size) / float(grid_h))
    w_pos = width_ids * (float(grid_size) / float(grid_w))

    cos_parts = []
    sin_parts = []
    for pos, dim in [(d_pos, d_dim), (h_pos, h_dim), (w_pos, w_dim)]:
        omega = torch.arange(dim // 2, dtype=torch.float32) / (dim / 2.0)
        omega = 1.0 / (10000.0 ** omega)
        freq = torch.einsum("n,f->nf", pos, omega)  # [P, dim//2]
        # Exact upstream modules.py:72-73 uses .repeat(..., 2), NOT repeat_interleave
        cos_parts.append(freq.cos().repeat(1, 2))
        sin_parts.append(freq.sin().repeat(1, 2))

    cos = torch.cat(cos_parts, dim=-1).view(1, 1, P, d_dim + h_dim + w_dim).contiguous()
    sin = torch.cat(sin_parts, dim=-1).view(1, 1, P, d_dim + h_dim + w_dim).contiguous()
    return cos, sin


def _apply_rope_24(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor, rot_dim: int) -> torch.Tensor:
    """Apply precomputed 3D RoPE to [B, H, N, head_dim] on channels [:rot_dim], leaving [rot_dim:] untouched."""
    x_rot = x[..., :rot_dim]
    y = x_rot.unflatten(-1, (-1, 2))
    y1, y2 = y.unbind(dim=-1)
    y_swap = torch.stack((-y2, y1), dim=-1).flatten(-2)
    c = cos.to(dtype=x_rot.dtype)
    s = sin.to(dtype=x_rot.dtype)
    rot = x_rot * c + y_swap * s
    if rot_dim < x.shape[-1]:
        return torch.cat([rot, x[..., rot_dim:]], dim=-1)
    return rot


def _pad_head(t: torch.Tensor, pad: int) -> torch.Tensor:
    if pad == 0:
        return t
    return F.pad(t, (0, pad))


class FastAdaLNBlock(nn.Module):
    """Exact accelerated replica of FWAdaLNBlock with broadcast modulation and padded mask-free SDPA."""

    def __init__(self, blk: nn.Module, head_align: int = 8):
        super().__init__()
        attn = blk.attn
        self.dim = int(attn.qkv.in_features)
        self.num_heads = int(attn.num_heads)
        self.head_dim = int(attn.head_dim)
        self.rot_dim = int(attn.d_dim + attn.h_dim + attn.w_dim)
        self.scale = float(attn.scale)
        self.head_pad = (head_align - (self.head_dim % head_align)) % head_align if head_align > 1 else 0

        self.norm1_w = nn.Parameter(blk.norm1.weight.detach().clone(), requires_grad=False)
        self.norm1_b = nn.Parameter(blk.norm1.bias.detach().clone(), requires_grad=False)
        self.norm1_eps = float(blk.norm1.eps)

        self.norm2_w = nn.Parameter(blk.norm2.weight.detach().clone(), requires_grad=False)
        self.norm2_b = nn.Parameter(blk.norm2.bias.detach().clone(), requires_grad=False)
        self.norm2_eps = float(blk.norm2.eps)

        qkv_w = attn.qkv.weight.detach().clone()
        self.qkv_w = nn.Parameter(qkv_w, requires_grad=False)
        self.kv_w = nn.Parameter(qkv_w[self.dim :].contiguous(), requires_grad=False)
        if attn.qkv.bias is not None:
            qkv_b = attn.qkv.bias.detach().clone()
            self.qkv_b = nn.Parameter(qkv_b, requires_grad=False)
            self.kv_b = nn.Parameter(qkv_b[self.dim :].contiguous(), requires_grad=False)
        else:
            self.register_parameter("qkv_b", None)
            self.register_parameter("kv_b", None)

        self.proj_w = nn.Parameter(attn.proj.weight.detach().clone(), requires_grad=False)
        self.proj_b = nn.Parameter(attn.proj.bias.detach().clone(), requires_grad=False) if attn.proj.bias is not None else None

        self.fc1_w = nn.Parameter(blk.mlp.fc1.weight.detach().clone(), requires_grad=False)
        self.fc1_b = nn.Parameter(blk.mlp.fc1.bias.detach().clone(), requires_grad=False) if blk.mlp.fc1.bias is not None else None
        self.fc2_w = nn.Parameter(blk.mlp.fc2.weight.detach().clone(), requires_grad=False)
        self.fc2_b = nn.Parameter(blk.mlp.fc2.bias.detach().clone(), requires_grad=False) if blk.mlp.fc2.bias is not None else None

        # adaLN_modulation = Sequential(SiLU(), Linear(dim, 6*dim))
        mod_lin = blk.adaLN_modulation[1]
        self.mod_w = nn.Parameter(mod_lin.weight.detach().clone(), requires_grad=False)
        self.mod_b = nn.Parameter(mod_lin.bias.detach().clone(), requires_grad=False)

    def _adaln(self, z: torch.Tensor):
        # z: [B, T_w, D] -> 6 tensors of shape [B, T_w, 1, D]
        m = F.linear(F.silu(z), self.mod_w, self.mod_b).unsqueeze(2)
        return m.chunk(6, dim=-1)

    def _mlp_step(self, x: torch.Tensor, shift_mlp: torch.Tensor, scale_mlp: torch.Tensor, gate_mlp: torch.Tensor) -> torch.Tensor:
        h = F.layer_norm(x, (self.dim,), self.norm2_w, self.norm2_b, self.norm2_eps)
        h = h * (1.0 + scale_mlp) + shift_mlp
        h = F.gelu(F.linear(h, self.fc1_w, self.fc1_b))
        h = F.linear(h, self.fc2_w, self.fc2_b)
        return x + gate_mlp * h

    def forward_1frame(
        self, x: torch.Tensor, z: torch.Tensor, cos_f0: torch.Tensor, sin_f0: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """h=0: x [B, 1, P, D], z [B, 1, D] -> (x_out [B, 1, P, D], k0_pad, v0_pad)."""
        B, _, P, D = x.shape
        shift_msa, scale_msa, gate_msa, shift_mlp, scale_mlp, gate_mlp = self._adaln(z)
        h = F.layer_norm(x, (self.dim,), self.norm1_w, self.norm1_b, self.norm1_eps)
        h = (h * (1.0 + scale_msa) + shift_msa).reshape(B, P, D)

        qkv = F.linear(h, self.qkv_w, self.qkv_b).view(B, P, 3, self.num_heads, self.head_dim)
        q, k, v = qkv.unbind(dim=2)
        q = _apply_rope_24(q.transpose(1, 2), cos_f0, sin_f0, self.rot_dim)
        k = _apply_rope_24(k.transpose(1, 2), cos_f0, sin_f0, self.rot_dim)
        v = v.transpose(1, 2)

        q_p = _pad_head(q, self.head_pad)
        k_p = _pad_head(k, self.head_pad)
        v_p = _pad_head(v, self.head_pad)
        with sdpa_kernel(FAST_SDPA_BACKENDS):
            out = F.scaled_dot_product_attention(q_p, k_p, v_p, attn_mask=None, dropout_p=0.0, scale=self.scale)
        out = out[..., : self.head_dim].transpose(1, 2).reshape(B, 1, P, D)
        y = F.linear(out, self.proj_w, self.proj_b)
        x = x + y * gate_msa
        x = self._mlp_step(x, shift_mlp, scale_mlp, gate_mlp)
        return x, k_p, v_p

    def forward_cached_f1(
        self,
        x1: torch.Tensor,
        z1: torch.Tensor,
        k0_pad: torch.Tensor,
        v0_pad: torch.Tensor,
        cos_f1: torch.Tensor,
        sin_f1: torch.Tensor,
    ) -> torch.Tensor:
        """h=1: x1 [B, 1, P, D], z1 [B, 1, D] attending to exact cached post-RoPE (k0_pad, v0_pad)."""
        B, _, P, D = x1.shape
        shift_msa, scale_msa, gate_msa, shift_mlp, scale_mlp, gate_mlp = self._adaln(z1)
        h1 = F.layer_norm(x1, (self.dim,), self.norm1_w, self.norm1_b, self.norm1_eps)
        h1 = (h1 * (1.0 + scale_msa) + shift_msa).reshape(B, P, D)

        qkv1 = F.linear(h1, self.qkv_w, self.qkv_b).view(B, P, 3, self.num_heads, self.head_dim)
        q1, k1, v1 = qkv1.unbind(dim=2)
        q1 = _pad_head(_apply_rope_24(q1.transpose(1, 2), cos_f1, sin_f1, self.rot_dim), self.head_pad)
        k1 = _pad_head(_apply_rope_24(k1.transpose(1, 2), cos_f1, sin_f1, self.rot_dim), self.head_pad)
        v1 = _pad_head(v1.transpose(1, 2), self.head_pad)

        k_cat = torch.cat([k0_pad, k1], dim=2)
        v_cat = torch.cat([v0_pad, v1], dim=2)
        with sdpa_kernel(FAST_SDPA_BACKENDS):
            out1 = F.scaled_dot_product_attention(q1, k_cat, v_cat, attn_mask=None, dropout_p=0.0, scale=self.scale)
        out1 = out1[..., : self.head_dim].transpose(1, 2).reshape(B, 1, P, D)
        y1 = F.linear(out1, self.proj_w, self.proj_b)
        x1 = x1 + y1 * gate_msa
        x1 = self._mlp_step(x1, shift_mlp, scale_mlp, gate_mlp)
        return x1

    def forward_2frame_full(
        self, x: torch.Tensor, z: torch.Tensor, cos_2f: torch.Tensor, sin_2f: torch.Tensor
    ) -> torch.Tensor:
        """h>=2, layers 0..depth-2: x [B, 2, P, D], z [B, 2, D] with broadcast AdaLN + mask-free split SDPA."""
        B, _, P, D = x.shape
        L = 2 * P
        shift_msa, scale_msa, gate_msa, shift_mlp, scale_mlp, gate_mlp = self._adaln(z)
        h = F.layer_norm(x, (self.dim,), self.norm1_w, self.norm1_b, self.norm1_eps)
        h = (h * (1.0 + scale_msa) + shift_msa).reshape(B, L, D)

        qkv = F.linear(h, self.qkv_w, self.qkv_b).view(B, L, 3, self.num_heads, self.head_dim)
        q, k, v = qkv.unbind(dim=2)
        q = _pad_head(_apply_rope_24(q.transpose(1, 2), cos_2f, sin_2f, self.rot_dim), self.head_pad)
        k = _pad_head(_apply_rope_24(k.transpose(1, 2), cos_2f, sin_2f, self.rot_dim), self.head_pad)
        v = _pad_head(v.transpose(1, 2), self.head_pad)

        q0, q1 = q[:, :, :P, :], q[:, :, P:, :]
        k0, v0 = k[:, :, :P, :], v[:, :, :P, :]
        with sdpa_kernel(FAST_SDPA_BACKENDS):
            out0 = F.scaled_dot_product_attention(q0, k0, v0, attn_mask=None, dropout_p=0.0, scale=self.scale)
            out1 = F.scaled_dot_product_attention(q1, k, v, attn_mask=None, dropout_p=0.0, scale=self.scale)
        out = torch.cat([out0, out1], dim=2)[..., : self.head_dim].transpose(1, 2).reshape(B, 2, P, D)
        y = F.linear(out, self.proj_w, self.proj_b)
        x = x + y * gate_msa
        x = self._mlp_step(x, shift_mlp, scale_mlp, gate_mlp)
        return x

    def forward_2frame_last(
        self,
        x: torch.Tensor,
        z: torch.Tensor,
        cos_f0: torch.Tensor,
        sin_f0: torch.Tensor,
        cos_f1: torch.Tensor,
        sin_f1: torch.Tensor,
    ) -> torch.Tensor:
        """h>=2, final layer: compute only post-RoPE (K0, V0) for f0; full path on f1 only."""
        B, _, P, D = x.shape
        shift_msa, scale_msa, gate_msa, shift_mlp, scale_mlp, gate_mlp = self._adaln(z)
        x0 = x[:, 0:1]
        x1 = x[:, 1:2]

        h0 = F.layer_norm(x0, (self.dim,), self.norm1_w, self.norm1_b, self.norm1_eps)
        h0 = (h0 * (1.0 + scale_msa[:, 0:1]) + shift_msa[:, 0:1]).reshape(B, P, D)
        kv0 = F.linear(h0, self.kv_w, self.kv_b).view(B, P, 2, self.num_heads, self.head_dim)
        k0, v0 = kv0.unbind(dim=2)
        k0 = _pad_head(_apply_rope_24(k0.transpose(1, 2), cos_f0, sin_f0, self.rot_dim), self.head_pad)
        v0 = _pad_head(v0.transpose(1, 2), self.head_pad)

        h1 = F.layer_norm(x1, (self.dim,), self.norm1_w, self.norm1_b, self.norm1_eps)
        h1 = (h1 * (1.0 + scale_msa[:, 1:2]) + shift_msa[:, 1:2]).reshape(B, P, D)
        qkv1 = F.linear(h1, self.qkv_w, self.qkv_b).view(B, P, 3, self.num_heads, self.head_dim)
        q1, k1, v1 = qkv1.unbind(dim=2)
        q1 = _pad_head(_apply_rope_24(q1.transpose(1, 2), cos_f1, sin_f1, self.rot_dim), self.head_pad)
        k1 = _pad_head(_apply_rope_24(k1.transpose(1, 2), cos_f1, sin_f1, self.rot_dim), self.head_pad)
        v1 = _pad_head(v1.transpose(1, 2), self.head_pad)

        k_cat = torch.cat([k0, k1], dim=2)
        v_cat = torch.cat([v0, v1], dim=2)
        with sdpa_kernel(FAST_SDPA_BACKENDS):
            out1 = F.scaled_dot_product_attention(q1, k_cat, v_cat, attn_mask=None, dropout_p=0.0, scale=self.scale)
        out1 = out1[..., : self.head_dim].transpose(1, 2).reshape(B, 1, P, D)
        y1 = F.linear(out1, self.proj_w, self.proj_b)
        x1 = x1 + y1 * gate_msa[:, 1:2]
        x1 = self._mlp_step(x1, shift_mlp[:, 1:2], scale_mlp[:, 1:2], gate_mlp[:, 1:2])
        return x1


class FastAdaLNCore(nn.Module):
    """Exact accelerated VisionTransformerAdaLN core with 3 specialized entrypoints."""

    def __init__(self, orig_pred: nn.Module, head_align: int = 8):
        super().__init__()
        self.dim = int(orig_pred.predictor_total_embed_dim)
        self.vis_embed_dim = int(orig_pred.predictor_embed_dim)
        self.proprio_emb_dim = int(orig_pred.proprio_emb_dim)
        self.grid_h = int(orig_pred.grid_height)
        self.grid_w = int(orig_pred.grid_width)
        self.num_patches = self.grid_h * self.grid_w

        attn0 = orig_pred.predictor_blocks[0].attn
        cos_f0, sin_f0 = _build_frame_rope_tables(
            0, self.grid_h, self.grid_w, int(attn0.d_dim), int(attn0.h_dim), int(attn0.w_dim), int(attn0.grid_size)
        )
        cos_f1, sin_f1 = _build_frame_rope_tables(
            1, self.grid_h, self.grid_w, int(attn0.d_dim), int(attn0.h_dim), int(attn0.w_dim), int(attn0.grid_size)
        )
        self.register_buffer("cos_f0", cos_f0)
        self.register_buffer("sin_f0", sin_f0)
        self.register_buffer("cos_f1", cos_f1)
        self.register_buffer("sin_f1", sin_f1)
        self.register_buffer("cos_2f", torch.cat([cos_f0, cos_f1], dim=2).contiguous())
        self.register_buffer("sin_2f", torch.cat([sin_f0, sin_f1], dim=2).contiguous())

        self.blocks = nn.ModuleList([FastAdaLNBlock(b, head_align=head_align) for b in orig_pred.predictor_blocks])

        self.pred_embed_w = nn.Parameter(orig_pred.predictor_embed.weight.detach().clone(), requires_grad=False)
        self.pred_embed_b = nn.Parameter(orig_pred.predictor_embed.bias.detach().clone(), requires_grad=False)

        self.pred_norm_w = nn.Parameter(orig_pred.predictor_norm.weight.detach().clone(), requires_grad=False)
        self.pred_norm_b = nn.Parameter(orig_pred.predictor_norm.bias.detach().clone(), requires_grad=False)
        self.pred_norm_eps = float(orig_pred.predictor_norm.eps)

        self.pred_proj_w = nn.Parameter(orig_pred.predictor_proj.weight.detach().clone(), requires_grad=False)
        self.pred_proj_b = nn.Parameter(orig_pred.predictor_proj.bias.detach().clone(), requires_grad=False)

        self.act_enc_w = nn.Parameter(orig_pred.action_encoder.weight.detach().clone(), requires_grad=False)
        self.act_enc_b = nn.Parameter(orig_pred.action_encoder.bias.detach().clone(), requires_grad=False)

    def _finish_frame(self, x1: torch.Tensor) -> Tuple[torch.Tensor, Optional[torch.Tensor]]:
        """x1: [B, 1, P, D] -> (vis_next [B, P, D_out], prop_next [B, P, D_p] or None)."""
        x1 = F.layer_norm(x1, (self.dim,), self.pred_norm_w, self.pred_norm_b, self.pred_norm_eps).squeeze(1)
        if self.proprio_emb_dim > 0:
            v_feat = x1[..., : -self.proprio_emb_dim]
            p_feat = x1[..., -self.proprio_emb_dim :]
        else:
            v_feat = x1
            p_feat = None
        vis_next = F.linear(v_feat, self.pred_proj_w, self.pred_proj_b)
        return vis_next, p_feat

    def step0(
        self, x0: torch.Tensor, z0: torch.Tensor
    ) -> Tuple[torch.Tensor, Optional[torch.Tensor], List[torch.Tensor], List[torch.Tensor]]:
        x = x0.unsqueeze(1)
        z = z0.unsqueeze(1)
        ks: List[torch.Tensor] = []
        vs: List[torch.Tensor] = []
        for blk in self.blocks:
            x, k, v = blk.forward_1frame(x, z, self.cos_f0, self.sin_f0)
            ks.append(k)
            vs.append(v)
        vis_next, prop_next = self._finish_frame(x)
        return vis_next, prop_next, ks, vs

    def step1_cached(
        self, x1: torch.Tensor, z1: torch.Tensor, k0_list: List[torch.Tensor], v0_list: List[torch.Tensor]
    ) -> Tuple[torch.Tensor, Optional[torch.Tensor]]:
        x = x1.unsqueeze(1)
        z = z1.unsqueeze(1)
        for i, blk in enumerate(self.blocks):
            x = blk.forward_cached_f1(x, z, k0_list[i], v0_list[i], self.cos_f1, self.sin_f1)
        return self._finish_frame(x)

    def step2_plus(self, x2f: torch.Tensor, z2f: torch.Tensor) -> Tuple[torch.Tensor, Optional[torch.Tensor]]:
        """x2f: [B, 2, P, D], z2f: [B, 2, D] -> (vis_next, prop_next)."""
        x = x2f
        n_blocks = len(self.blocks)
        for i in range(n_blocks - 1):
            x = self.blocks[i].forward_2frame_full(x, z2f, self.cos_2f, self.sin_2f)
        x1 = self.blocks[n_blocks - 1].forward_2frame_last(
            x, z2f, self.cos_f0, self.sin_f0, self.cos_f1, self.sin_f1
        )
        return self._finish_frame(x1)


class FastAdaLNUnroll:
    """Drop-in accelerated unroll callable for frozen EncPredWM (pred_type='AdaLN', ctxt_window=2)."""

    def __init__(
        self,
        wm_model,
        compile_mode: Optional[str] = "default",
        head_align: int = 8,
        use_kv_cache_h1: bool = True,
    ):
        inner = wm_model.model
        pred = inner.predictor
        assert inner.pred_type == "AdaLN", f"Expected pred_type='AdaLN', got {inner.pred_type}"
        assert wm_model.ctxt_window == 2, f"Expected ctxt_window=2, got {wm_model.ctxt_window}"
        assert wm_model.proprio_mode == "predict_proprio", f"Unsupported proprio_mode: {wm_model.proprio_mode}"
        assert pred.action_encoder_inpred, "FastAdaLNUnroll requires action_encoder_inpred=True"
        assert not pred.proprio_encoder_inpred, "FastAdaLNUnroll requires proprio_encoder_inpred=False"
        assert pred.cond_tokens == 0 and pred.proprio_encoding == "feature"
        assert pred.use_rope, "FastAdaLNUnroll requires use_rope=True"
        assert getattr(pred, "attn_mask", None) is not None, "FastAdaLNUnroll requires causal attn_mask"

        self.wm_model = wm_model
        self.inner = inner
        self.grid_size = int(wm_model.grid_size)
        self.num_patches = self.grid_size * self.grid_size
        self.normalize_reps = bool(wm_model.normalize_reps)
        self.use_kv_cache_h1 = bool(use_kv_cache_h1)
        self.compile_mode = compile_mode

        device = next(pred.parameters()).device
        self.core = FastAdaLNCore(pred, head_align=head_align).to(device=device).eval()

        if compile_mode is not None and compile_mode != "none":
            self._step0 = torch.compile(self.core.step0, mode=compile_mode, dynamic=False)
            self._step1_cached = torch.compile(self.core.step1_cached, mode=compile_mode, dynamic=False)
            self._step2_plus = torch.compile(self.core.step2_plus, mode=compile_mode, dynamic=False)
        else:
            self._step0 = self.core.step0
            self._step1_cached = self.core.step1_cached
            self._step2_plus = self.core.step2_plus

    def unroll(
        self,
        z_ctxt,
        act_suffix: torch.Tensor,
        return_final_only: bool = False,
        debug: bool = False,
    ):
        T, B, _ = act_suffix.shape
        is_td = isinstance(z_ctxt, TensorDict)
        if is_td or isinstance(z_ctxt, dict):
            z0_vis = z_ctxt["visual"]  # [1, 1, 1, H, W, D_v]
            z0_prop = z_ctxt["proprio"]  # [1, 1, P, D_p]
        else:
            z0_vis = z_ctxt
            z0_prop = None

        assert z0_vis.shape[1] == 1, f"FastAdaLNUnroll expects single-frame context z0_vis.shape[1]==1, got {z0_vis.shape}"
        D_v = z0_vis.shape[-1]
        P = self.num_patches

        # Encode all T action steps once via predictor's action_encoder: [T, B, A] -> [B, T, D_total]
        act_bt = act_suffix.transpose(0, 1).contiguous()
        z_all = F.linear(act_bt, self.core.act_enc_w, self.core.act_enc_b)  # [B, T, D_total]

        # Embed initial frame ONCE on B=1, then expand to B!
        vis0_1 = z0_vis[:, 0].reshape(1, P, D_v)
        vis0_emb_1 = F.linear(vis0_1, self.core.pred_embed_w, self.core.pred_embed_b)  # [1, P, D_emb]
        if z0_prop is not None:
            prop0_1 = z0_prop[:, 0]  # [1, P, D_p]
            tok0 = torch.cat([vis0_emb_1, prop0_1], dim=-1).expand(B, P, self.core.dim)
        else:
            tok0 = vis0_emb_1.expand(B, P, self.core.dim)

        if not return_final_only:
            vis_history = [vis0_1.expand(B, P, D_v)]
            prop_history = [z0_prop[:, 0].expand(B, P, z0_prop.shape[-1])] if z0_prop is not None else None

        # Step h = 0
        vis_cur, prop_cur, k0_list, v0_list = self._step0(tok0, z_all[:, 0].contiguous())
        if self.normalize_reps:
            vis_cur = F.layer_norm(vis_cur, (D_v,))

        if not return_final_only:
            vis_history.append(vis_cur)
            if prop_history is not None:
                prop_history.append(prop_cur)

        # Steps h = 1 .. T - 1
        tok_prev = tok0
        for h in range(1, T):
            vis_cur_emb = F.linear(vis_cur, self.core.pred_embed_w, self.core.pred_embed_b)
            if prop_cur is not None:
                tok_cur = torch.cat([vis_cur_emb, prop_cur], dim=-1)
            else:
                tok_cur = vis_cur_emb

            if h == 1 and self.use_kv_cache_h1:
                vis_next, prop_next = self._step1_cached(tok_cur, z_all[:, 1].contiguous(), k0_list, v0_list)
                k0_list = None
                v0_list = None
            else:
                x2f = torch.stack([tok_prev, tok_cur], dim=1)  # [B, 2, P, D]
                z2f = z_all[:, h - 1 : h + 1].contiguous()  # [B, 2, D] T-invariant stride
                vis_next, prop_next = self._step2_plus(x2f, z2f)

            if self.normalize_reps:
                vis_next = F.layer_norm(vis_next, (D_v,))

            if not return_final_only:
                vis_history.append(vis_next)
                if prop_history is not None:
                    prop_history.append(prop_next)

            tok_prev = tok_cur
            vis_cur = vis_next
            prop_cur = prop_next

        if return_final_only:
            vis_out = vis_cur.view(1, B, 1, self.grid_size, self.grid_size, D_v)
            if is_td:
                return TensorDict({"visual": vis_out, "proprio": prop_cur.unsqueeze(0)})
            return vis_out

        vis_all = torch.stack(vis_history, dim=0).view(T + 1, B, 1, self.grid_size, self.grid_size, D_v)
        if is_td:
            return TensorDict({"visual": vis_all, "proprio": torch.stack(prop_history, dim=0)})
        return vis_all

    def __call__(self, z_ctxt, act_suffix=None, debug: bool = False):
        return self.unroll(z_ctxt, act_suffix=act_suffix, return_final_only=False, debug=debug)


def get_or_create_fast_adaln_unroll(
    wm_model,
    compile_mode: Optional[str] = "default",
    head_align: int = 8,
    use_kv_cache_h1: bool = True,
    dtype_tag: str = "fp16",
) -> FastAdaLNUnroll:
    """Cache FastAdaLNUnroll on wm_model so alternating paired arms never re-compile."""
    cache = getattr(wm_model, "_fast_adaln_unroll_cache", None)
    if cache is None:
        cache = {}
        setattr(wm_model, "_fast_adaln_unroll_cache", cache)
    key = (compile_mode, int(head_align), bool(use_kv_cache_h1), str(dtype_tag))
    if key not in cache:
        cache[key] = FastAdaLNUnroll(
            wm_model,
            compile_mode=compile_mode,
            head_align=int(head_align),
            use_kv_cache_h1=bool(use_kv_cache_h1),
        )
    return cache[key]
