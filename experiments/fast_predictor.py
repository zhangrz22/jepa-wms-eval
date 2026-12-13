"""Exact, training-free accelerated ViTPredictor & unroll for frozen DINO-WM (opt-in).

Mathematically equivalent (within BF16 rounding) to upstream ViTPredictor + EncPredWM.unroll:
  1. Exact 414 -> 416 zero-padding on Linear weights/activations (restores 16B Tensor Core alignment
     while keeping LayerNorm exact over the original 414 channels).
  2. Mask-free block-causal split SDPA (h=0: single mask-free SDPA; h>=1: f0->f0 + f1->[f0,f1],
     enabling FlashAttention / cuDNN Attention and eliminating 25% masked quadrant FLOPs).
  3. Last-layer f0 skip (final transformer layer computes only K0, V0 for frame 0; Q1, SDPA,
     to_out, FFN, and final LayerNorm run on frame 1 only).
  4. Differentiable h=0 -> h=1 per-layer (K0, V0) KV-cache (frame 0 at h=1 is identical to h=0
     in slot 0 and causally attends only to itself; preserves exact autograd through a0).
  5. Minimal-history sliding window + optional final-frame output (when objective only uses t=T).
"""
from typing import List, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F
from einops import rearrange
from tensordict.tensordict import TensorDict
from torch.nn.attention import SDPBackend, sdpa_kernel

FAST_SDPA_BACKENDS = [
    SDPBackend.FLASH_ATTENTION,
    SDPBackend.CUDNN_ATTENTION,
    SDPBackend.EFFICIENT_ATTENTION,
    SDPBackend.MATH,
]


def _pad_in(weight: torch.Tensor, pad: int) -> torch.Tensor:
    """Zero-pad Linear weight [out, in] along input dim -> [out, in + pad]."""
    if pad == 0:
        return weight.detach().clone()
    return F.pad(weight.detach(), (0, pad))


def _pad_out(weight: torch.Tensor, bias: Optional[torch.Tensor], pad: int) -> Tuple[torch.Tensor, Optional[torch.Tensor]]:
    """Zero-pad Linear weight [out, in] and bias [out] along output dim."""
    if pad == 0:
        return weight.detach().clone(), (bias.detach().clone() if bias is not None else None)
    w_pad = F.pad(weight.detach(), (0, 0, 0, pad))
    b_pad = F.pad(bias.detach(), (0, pad)) if bias is not None else None
    return w_pad, b_pad


class FastViTBlock(nn.Module):
    """Exact accelerated replica of one (Attention, FeedForward) block in ViTPredictor."""

    def __init__(self, attn_mod: nn.Module, ff_mod: nn.Module, dim: int, pad: int):
        super().__init__()
        self.dim = dim
        self.pad = pad
        self.heads = int(attn_mod.heads)
        self.dim_head = int(attn_mod.dim_head)
        self.inner_dim = self.heads * self.dim_head
        self.scale = float(attn_mod.scale)

        # Keep exact LayerNorm modules (dim=414) with frozen params
        self.attn_norm_w = nn.Parameter(attn_mod.norm.weight.detach().clone(), requires_grad=False)
        self.attn_norm_b = nn.Parameter(attn_mod.norm.bias.detach().clone(), requires_grad=False)
        self.attn_norm_eps = float(attn_mod.norm.eps)

        # Padded QKV weight: [3 * inner_dim, dim + pad] (no bias in upstream ViTPredictor)
        qkv_w = _pad_in(attn_mod.to_qkv.weight, pad)
        self.to_qkv_w = nn.Parameter(qkv_w, requires_grad=False)
        # Separate KV slice [2 * inner_dim, dim + pad] for last-layer f0 skip
        self.to_kv_w = nn.Parameter(qkv_w[self.inner_dim :].contiguous(), requires_grad=False)
        if attn_mod.to_qkv.bias is not None:
            qkv_b = attn_mod.to_qkv.bias.detach().clone()
            self.to_qkv_b = nn.Parameter(qkv_b, requires_grad=False)
            self.to_kv_b = nn.Parameter(qkv_b[self.inner_dim :].contiguous(), requires_grad=False)
        else:
            self.register_parameter("to_qkv_b", None)
            self.register_parameter("to_kv_b", None)

        # to_out[0] is Linear(inner_dim, dim)
        to_out_lin = attn_mod.to_out[0] if isinstance(attn_mod.to_out, nn.Sequential) else attn_mod.to_out
        out_w, out_b = _pad_out(to_out_lin.weight, to_out_lin.bias, pad)
        self.to_out_w = nn.Parameter(out_w, requires_grad=False)
        self.to_out_b = nn.Parameter(out_b, requires_grad=False) if out_b is not None else None

        # FeedForward: Sequential(LayerNorm, Linear(dim, mlp), GELU, Dropout, Linear(mlp, dim), Dropout)
        ff_norm = ff_mod.net[0]
        fc1 = ff_mod.net[1]
        fc2 = ff_mod.net[4]
        self.ff_norm_w = nn.Parameter(ff_norm.weight.detach().clone(), requires_grad=False)
        self.ff_norm_b = nn.Parameter(ff_norm.bias.detach().clone(), requires_grad=False)
        self.ff_norm_eps = float(ff_norm.eps)

        self.fc1_w = nn.Parameter(_pad_in(fc1.weight, pad), requires_grad=False)
        self.fc1_b = nn.Parameter(fc1.bias.detach().clone(), requires_grad=False) if fc1.bias is not None else None
        fc2_w, fc2_b = _pad_out(fc2.weight, fc2.bias, pad)
        self.fc2_w = nn.Parameter(fc2_w, requires_grad=False)
        self.fc2_b = nn.Parameter(fc2_b, requires_grad=False) if fc2_b is not None else None

    def _norm_pad(self, x: torch.Tensor, w: torch.Tensor, b: torch.Tensor, eps: float) -> torch.Tensor:
        y = F.layer_norm(x, (self.dim,), w, b, eps)
        if self.pad > 0:
            y = F.pad(y, (0, self.pad))
        return y

    def _out_proj(self, out: torch.Tensor) -> torch.Tensor:
        y = F.linear(out, self.to_out_w, self.to_out_b)
        if self.pad > 0:
            y = y[..., : self.dim]
        return y

    def _ffn(self, x: torch.Tensor) -> torch.Tensor:
        h = self._norm_pad(x, self.ff_norm_w, self.ff_norm_b, self.ff_norm_eps)
        h = F.gelu(F.linear(h, self.fc1_w, self.fc1_b))
        h = F.linear(h, self.fc2_w, self.fc2_b)
        if self.pad > 0:
            h = h[..., : self.dim]
        return h

    def forward_1frame(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Step h=0: single frame [B, P, D]. Returns (x_out, k, v) for h=1 KV cache."""
        B, P, _ = x.shape
        h = self._norm_pad(x, self.attn_norm_w, self.attn_norm_b, self.attn_norm_eps)
        qkv = F.linear(h, self.to_qkv_w, self.to_qkv_b)
        q, k, v = qkv.view(B, P, 3, self.heads, self.dim_head).unbind(dim=2)
        q = q.transpose(1, 2)
        k = k.transpose(1, 2)
        v = v.transpose(1, 2)
        with sdpa_kernel(FAST_SDPA_BACKENDS):
            out = F.scaled_dot_product_attention(q, k, v, attn_mask=None, dropout_p=0.0, scale=self.scale)
        out = out.transpose(1, 2).reshape(B, P, self.inner_dim)
        x = x + self._out_proj(out)
        x = x + self._ffn(x)
        return x, k, v

    def forward_cached_f1(self, x1: torch.Tensor, k0: torch.Tensor, v0: torch.Tensor) -> torch.Tensor:
        """Step h=1: compute frame 1 [B, P, D] reusing exact (k0, v0) from h=0."""
        B, P, _ = x1.shape
        h1 = self._norm_pad(x1, self.attn_norm_w, self.attn_norm_b, self.attn_norm_eps)
        qkv1 = F.linear(h1, self.to_qkv_w, self.to_qkv_b)
        q1, k1, v1 = qkv1.view(B, P, 3, self.heads, self.dim_head).unbind(dim=2)
        q1 = q1.transpose(1, 2)
        k = torch.cat([k0, k1.transpose(1, 2)], dim=2)
        v = torch.cat([v0, v1.transpose(1, 2)], dim=2)
        with sdpa_kernel(FAST_SDPA_BACKENDS):
            out1 = F.scaled_dot_product_attention(q1, k, v, attn_mask=None, dropout_p=0.0, scale=self.scale)
        out1 = out1.transpose(1, 2).reshape(B, P, self.inner_dim)
        x1 = x1 + self._out_proj(out1)
        x1 = x1 + self._ffn(x1)
        return x1

    def forward_2frame_full(self, x: torch.Tensor, num_patches: int) -> torch.Tensor:
        """Steps h>=2, layers 0..depth-2: x [B, 2*P, D] with mask-free split SDPA."""
        B, L, _ = x.shape
        P = num_patches
        h = self._norm_pad(x, self.attn_norm_w, self.attn_norm_b, self.attn_norm_eps)
        qkv = F.linear(h, self.to_qkv_w, self.to_qkv_b)
        q, k, v = qkv.view(B, L, 3, self.heads, self.dim_head).unbind(dim=2)
        q = q.transpose(1, 2)
        k = k.transpose(1, 2)
        v = v.transpose(1, 2)
        q0, q1 = q[:, :, :P, :], q[:, :, P:, :]
        k0, v0 = k[:, :, :P, :], v[:, :, :P, :]
        with sdpa_kernel(FAST_SDPA_BACKENDS):
            out0 = F.scaled_dot_product_attention(q0, k0, v0, attn_mask=None, dropout_p=0.0, scale=self.scale)
            out1 = F.scaled_dot_product_attention(q1, k, v, attn_mask=None, dropout_p=0.0, scale=self.scale)
        out = torch.cat([out0, out1], dim=2).transpose(1, 2).reshape(B, L, self.inner_dim)
        x = x + self._out_proj(out)
        x = x + self._ffn(x)
        return x

    def forward_2frame_last(self, x: torch.Tensor, num_patches: int) -> torch.Tensor:
        """Steps h>=2, final layer: compute only K0,V0 for f0; full Q1/Attn/out/FFN for f1."""
        B, _, _ = x.shape
        P = num_patches
        x0 = x[:, :P, :]
        x1 = x[:, P:, :]

        h0 = self._norm_pad(x0, self.attn_norm_w, self.attn_norm_b, self.attn_norm_eps)
        kv0 = F.linear(h0, self.to_kv_w, self.to_kv_b)
        k0, v0 = kv0.view(B, P, 2, self.heads, self.dim_head).unbind(dim=2)

        h1 = self._norm_pad(x1, self.attn_norm_w, self.attn_norm_b, self.attn_norm_eps)
        qkv1 = F.linear(h1, self.to_qkv_w, self.to_qkv_b)
        q1, k1, v1 = qkv1.view(B, P, 3, self.heads, self.dim_head).unbind(dim=2)

        q1 = q1.transpose(1, 2)
        k = torch.cat([k0.transpose(1, 2), k1.transpose(1, 2)], dim=2)
        v = torch.cat([v0.transpose(1, 2), v1.transpose(1, 2)], dim=2)
        with sdpa_kernel(FAST_SDPA_BACKENDS):
            out1 = F.scaled_dot_product_attention(q1, k, v, attn_mask=None, dropout_p=0.0, scale=self.scale)
        out1 = out1.transpose(1, 2).reshape(B, P, self.inner_dim)
        x1 = x1 + self._out_proj(out1)
        x1 = x1 + self._ffn(x1)
        return x1


class FastViTPredictorCore(nn.Module):
    """Exact fast ViTPredictor core with 3 specialized entrypoints (h=0, h=1 cached, h>=2)."""

    def __init__(self, orig_predictor: nn.Module, num_patches: int = 256, align_to: int = 16):
        super().__init__()
        dim = int(orig_predictor.pos_embedding.shape[-1])
        pad = (align_to - (dim % align_to)) % align_to if align_to > 1 else 0
        self.dim = dim
        self.pad = pad
        self.num_patches = int(num_patches)

        # Slice pos embeddings for frame 0 and frame 1
        pos_emb = orig_predictor.pos_embedding.detach().clone()
        self.pos_emb_f0 = nn.Parameter(pos_emb[:, : self.num_patches, :].contiguous(), requires_grad=False)
        self.pos_emb_f1 = nn.Parameter(
            pos_emb[:, self.num_patches : 2 * self.num_patches, :].contiguous(), requires_grad=False
        )
        self.pos_emb_2f = nn.Parameter(pos_emb[:, : 2 * self.num_patches, :].contiguous(), requires_grad=False)

        self.blocks = nn.ModuleList(
            [FastViTBlock(attn, ff, dim=dim, pad=pad) for attn, ff in orig_predictor.transformer.layers]
        )
        self.final_norm_w = nn.Parameter(orig_predictor.transformer.norm.weight.detach().clone(), requires_grad=False)
        self.final_norm_b = nn.Parameter(orig_predictor.transformer.norm.bias.detach().clone(), requires_grad=False)
        self.final_norm_eps = float(orig_predictor.transformer.norm.eps)

    def step0(self, x0: torch.Tensor) -> Tuple[torch.Tensor, List[torch.Tensor], List[torch.Tensor]]:
        """h=0: single frame [B, P, D] -> (pred_f1 [B, P, D], k0_list, v0_list)."""
        x = x0 + self.pos_emb_f0
        ks: List[torch.Tensor] = []
        vs: List[torch.Tensor] = []
        for blk in self.blocks:
            x, k, v = blk.forward_1frame(x)
            ks.append(k)
            vs.append(v)
        x = F.layer_norm(x, (self.dim,), self.final_norm_w, self.final_norm_b, self.final_norm_eps)
        return x, ks, vs

    def step1_cached(
        self, x1: torch.Tensor, k0_list: List[torch.Tensor], v0_list: List[torch.Tensor]
    ) -> torch.Tensor:
        """h=1: frame 1 [B, P, D] attending to exact cached (K0, V0) from h=0 -> pred_f2 [B, P, D]."""
        x = x1 + self.pos_emb_f1
        for i, blk in enumerate(self.blocks):
            x = blk.forward_cached_f1(x, k0_list[i], v0_list[i])
        x = F.layer_norm(x, (self.dim,), self.final_norm_w, self.final_norm_b, self.final_norm_eps)
        return x

    def step2_plus(self, x2f: torch.Tensor) -> torch.Tensor:
        """h>=2: 2-frame input [B, 2*P, D] -> pred_next [B, P, D] (skips f0 in final layer)."""
        x = x2f + self.pos_emb_2f
        n_blocks = len(self.blocks)
        for i in range(n_blocks - 1):
            x = self.blocks[i].forward_2frame_full(x, self.num_patches)
        x1 = self.blocks[n_blocks - 1].forward_2frame_last(x, self.num_patches)
        x1 = F.layer_norm(x1, (self.dim,), self.final_norm_w, self.final_norm_b, self.final_norm_eps)
        return x1


class FastDinoWMUnroll:
    """Drop-in accelerated unroll callable for frozen EncPredWM (pred_type='dino_wm', ctxt_window=2)."""

    def __init__(
        self,
        wm_model,
        compile_mode: Optional[str] = "default",
        align_to: int = 16,
        use_kv_cache_h1: bool = True,
    ):
        inner = wm_model.model
        assert inner.pred_type == "dino_wm", f"FastDinoWMUnroll only supports dino_wm, got {inner.pred_type}"
        assert wm_model.ctxt_window == 2, f"FastDinoWMUnroll requires ctxt_window=2, got {wm_model.ctxt_window}"
        assert wm_model.proprio_mode == "predict_proprio", f"Unsupported proprio_mode: {wm_model.proprio_mode}"
        assert not inner.action_encoder_inpred, "FastDinoWMUnroll requires action_encoder_inpred=False"

        self.wm_model = wm_model
        self.inner = inner
        self.grid_size = int(wm_model.grid_size)
        self.num_patches = self.grid_size * self.grid_size
        self.normalize_reps = bool(wm_model.normalize_reps)
        self.use_kv_cache_h1 = bool(use_kv_cache_h1)
        self.compile_mode = compile_mode

        device = next(inner.predictor.parameters()).device
        self.core = FastViTPredictorCore(
            inner.predictor, num_patches=self.num_patches, align_to=align_to
        ).to(device=device)
        self.core.eval()

        # Compile individual entrypoints cleanly (step0, step1_cached, step2_plus)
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
        """Exact fast autoregressive rollout.

        Args:
            z_ctxt: TensorDict({"visual": [1, 1, 1, H, W, 384], "proprio": [1, 1, 256, 20]})
            act_suffix: [T, B, A]
            return_final_only: if True, returns TensorDict with T_out=1 (final predicted frame only),
                               cutting cat/memory and L2 objective cost when sum_all_diffs=False.
        """
        T, B, _ = act_suffix.shape
        is_td = isinstance(z_ctxt, TensorDict)
        if is_td or isinstance(z_ctxt, dict):
            z0_vis = z_ctxt["visual"]  # [1, 1, 1, H, W, D_v]
            z0_prop = z_ctxt["proprio"]  # [1, 1, P, D_p]
        else:
            z0_vis = z_ctxt
            z0_prop = None

        assert z0_vis.shape[1] == 1, f"FastDinoWMUnroll expects single-frame context z0_vis.shape[1]==1, got {z0_vis.shape}"
        D_v = z0_vis.shape[-1]
        D_p = z0_prop.shape[-1] if z0_prop is not None else 0
        P = self.num_patches

        # Flatten initial visual frame [1, 1, 1, H, W, D_v] -> [B, P, D_v]
        vis_prev = z0_vis[:, 0].reshape(1, P, D_v).expand(B, P, D_v)
        prop_prev = z0_prop[:, 0].expand(B, P, D_p) if z0_prop is not None else None

        # Encode all T action steps at once: [T, B, A] -> [B, T, P, D_a]
        act_bt = act_suffix.transpose(0, 1).contiguous()
        act_feats = self.inner.encode_act(act_bt)  # [B, T, P, D_a]

        if not return_final_only:
            vis_history = [vis_prev]
            prop_history = [prop_prev] if prop_prev is not None else None

        # Step h = 0 (single frame, produces exact KV cache for h = 1)
        a0 = act_feats[:, 0]
        if prop_prev is not None:
            x0 = torch.cat([vis_prev, prop_prev, a0], dim=-1)
        else:
            x0 = torch.cat([vis_prev, a0], dim=-1)

        pred0, k0_list, v0_list = self._step0(x0)
        vis_cur = pred0[..., :D_v]
        if self.normalize_reps:
            vis_cur = F.layer_norm(vis_cur, (D_v,))
        prop_cur = pred0[..., D_v : D_v + D_p] if prop_prev is not None else None

        if not return_final_only:
            vis_history.append(vis_cur)
            if prop_history is not None:
                prop_history.append(prop_cur)

        # Steps h = 1 .. T - 1
        tok_prev = x0  # [B, P, D] = (vis_{h-1}, prop_{h-1}, act_{h-1})
        for h in range(1, T):
            ah = act_feats[:, h]
            if prop_cur is not None:
                tok_cur = torch.cat([vis_cur, prop_cur, ah], dim=-1)
            else:
                tok_cur = torch.cat([vis_cur, ah], dim=-1)

            if h == 1 and self.use_kv_cache_h1:
                pred_h = self._step1_cached(tok_cur, k0_list, v0_list)
                # Free KV cache references immediately after h=1 (saves VRAM in no_grad; autograd keeps what it needs)
                k0_list = None
                v0_list = None
            else:
                x2f = torch.cat([tok_prev, tok_cur], dim=1)  # [B, 2*P, D]
                pred_h = self._step2_plus(x2f)

            vis_next = pred_h[..., :D_v]
            if self.normalize_reps:
                vis_next = F.layer_norm(vis_next, (D_v,))
            prop_next = pred_h[..., D_v : D_v + D_p] if prop_cur is not None else None

            if not return_final_only:
                vis_history.append(vis_next)
                if prop_history is not None:
                    prop_history.append(prop_next)

            tok_prev = tok_cur
            vis_cur = vis_next
            prop_cur = prop_next

        if return_final_only:
            # Shape: [1, B, 1, H, W, D_v] and [1, B, P, D_p]
            vis_out = vis_cur.view(1, B, 1, self.grid_size, self.grid_size, D_v)
            if is_td:
                prop_out = prop_cur.unsqueeze(0)
                return TensorDict({"visual": vis_out, "proprio": prop_out})
            return vis_out

        # Full history matching original unroll: [T+1, B, 1, H, W, D_v]
        vis_all = torch.stack(vis_history, dim=0).view(T + 1, B, 1, self.grid_size, self.grid_size, D_v)
        if is_td:
            prop_all = torch.stack(prop_history, dim=0)
            return TensorDict({"visual": vis_all, "proprio": prop_all})
        return vis_all

    def __call__(self, z_ctxt, act_suffix=None, debug: bool = False):
        return self.unroll(z_ctxt, act_suffix=act_suffix, return_final_only=False, debug=debug)


def get_or_create_fast_unroll(
    wm_model,
    compile_mode: Optional[str] = "default",
    align_to: int = 16,
    use_kv_cache_h1: bool = True,
    dtype_tag: str = "bf16",
) -> FastDinoWMUnroll:
    """Cache FastDinoWMUnroll on wm_model so alternating paired arms never re-compile."""
    cache = getattr(wm_model, "_fast_unroll_cache", None)
    if cache is None:
        cache = {}
        setattr(wm_model, "_fast_unroll_cache", cache)
    key = (compile_mode, int(align_to), bool(use_kv_cache_h1), str(dtype_tag))
    if key not in cache:
        cache[key] = FastDinoWMUnroll(
            wm_model,
            compile_mode=compile_mode,
            align_to=int(align_to),
            use_kv_cache_h1=bool(use_kv_cache_h1),
        )
    return cache[key]
