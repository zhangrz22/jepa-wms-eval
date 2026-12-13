"""RTX 5090 (SM120) Native FP8 accelerated ViTPredictor for frozen DINO-WM CEM forward (opt-in).

Design 2A (Tensor-wise static calibrated FP8 + torch._scaled_mm):
  - Pre-quantizes frozen 416-padded Linear weights once at init to column-major float8_e4m3fn.
  - Calibrates per-Linear scalar activation scale once during GPU warmup (1.2x absmax headroom,
    synthetic Gaussian actions -> zero episode/val96 tuning).
  - Under torch.compile(mode="default"), activation quantization fuses into preceding
    LayerNorm(414)+pad(416) and GELU(2048) kernels, calling cuBLASLt SM120 FP8 Tensor Cores
    via torch._scaled_mm(..., use_fast_accum=True) with fused BF16 bias epilogue.
  - Intended for Phase 1 CEM forward (B=300); Phase 2 Adam stays in exact BF16.
"""
from typing import List, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F
from tensordict.tensordict import TensorDict
from torch.nn.attention import sdpa_kernel

from experiments.fast_predictor import FAST_SDPA_BACKENDS, FastViTPredictorCore

FP8_MAX = 448.0


def quantize_weight_fp8(w: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
    """Quantize [N, K] weight to column-major [K, N] float8_e4m3fn + scalar FP32 scale_b."""
    absmax = w.detach().abs().max().float().clamp(min=1e-12)
    scale_b = (absmax / FP8_MAX).to(device=w.device, dtype=torch.float32)
    w_q = (w.detach().float() / scale_b).clamp(-FP8_MAX, FP8_MAX).to(torch.float8_e4m3fn)
    w_q_col = w_q.contiguous().t()  # [K, N] with strides (1, K)
    return w_q_col, scale_b


class FP8StaticLinear(nn.Module):
    """Calibrated tensor-wise FP8 Linear using torch._scaled_mm(use_fast_accum=True)."""

    def __init__(self, w_bf16: torch.Tensor, b_bf16: Optional[torch.Tensor] = None):
        super().__init__()
        w_q_col, scale_b = quantize_weight_fp8(w_bf16)
        self.register_buffer("w_q_col", w_q_col)
        self.register_buffer("scale_b", scale_b)
        if b_bf16 is not None:
            self.register_buffer("bias", b_bf16.detach().to(torch.bfloat16).contiguous())
        else:
            self.bias = None
        self.register_buffer("scale_a", torch.tensor(1.0 / FP8_MAX, device=w_bf16.device, dtype=torch.float32))
        self.register_buffer("inv_scale_a", torch.tensor(FP8_MAX, device=w_bf16.device, dtype=torch.float32))
        self.calibrating = False
        self._calib_absmax = 0.0

    def start_calib(self):
        self.calibrating = True
        self._calib_absmax = 0.0

    def finish_calib(self, headroom: float = 1.2):
        self.calibrating = False
        absmax = max(self._calib_absmax * float(headroom), 1e-12)
        sa = absmax / FP8_MAX
        self.scale_a.fill_(sa)
        self.inv_scale_a.fill_(1.0 / sa)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        orig_shape = x.shape[:-1]
        x2d = x.reshape(-1, x.shape[-1])
        if self.calibrating:
            cur_max = float(x2d.detach().abs().max().item())
            if cur_max > self._calib_absmax:
                self._calib_absmax = cur_max
            w_deq = (self.w_q_col.t().float() * self.scale_b).to(torch.bfloat16)
            y = F.linear(x2d.to(torch.bfloat16), w_deq, self.bias)
            return y.view(*orig_shape, -1)
        x_q = (x2d.to(torch.float32) * self.inv_scale_a).clamp(-FP8_MAX, FP8_MAX).to(torch.float8_e4m3fn)
        y = torch._scaled_mm(
            x_q,
            self.w_q_col,
            scale_a=self.scale_a,
            scale_b=self.scale_b,
            bias=self.bias,
            out_dtype=torch.bfloat16,
            use_fast_accum=True,
        )
        return y.view(*orig_shape, -1)


class FastViTBlockFP8(nn.Module):
    """FP8 accelerated replica of FastViTBlock (exact same mask-free split SDPA & f0-skip)."""

    def __init__(self, fast_blk):
        super().__init__()
        self.dim = fast_blk.dim
        self.pad = fast_blk.pad
        self.heads = fast_blk.heads
        self.dim_head = fast_blk.dim_head
        self.inner_dim = fast_blk.inner_dim
        self.scale = fast_blk.scale

        self.register_buffer("attn_norm_w", fast_blk.attn_norm_w.detach().clone())
        self.register_buffer("attn_norm_b", fast_blk.attn_norm_b.detach().clone())
        self.attn_norm_eps = fast_blk.attn_norm_eps

        self.register_buffer("ff_norm_w", fast_blk.ff_norm_w.detach().clone())
        self.register_buffer("ff_norm_b", fast_blk.ff_norm_b.detach().clone())
        self.ff_norm_eps = fast_blk.ff_norm_eps

        self.to_qkv = FP8StaticLinear(fast_blk.to_qkv_w, fast_blk.to_qkv_b)
        self.to_kv = FP8StaticLinear(fast_blk.to_kv_w, fast_blk.to_kv_b)
        self.to_out = FP8StaticLinear(fast_blk.to_out_w, fast_blk.to_out_b)
        self.fc1 = FP8StaticLinear(fast_blk.fc1_w, fast_blk.fc1_b)
        self.fc2 = FP8StaticLinear(fast_blk.fc2_w, fast_blk.fc2_b)

    def _norm_pad(self, x: torch.Tensor, w: torch.Tensor, b: torch.Tensor, eps: float) -> torch.Tensor:
        y = F.layer_norm(x, (self.dim,), w, b, eps)
        if self.pad > 0:
            y = F.pad(y, (0, self.pad))
        return y

    def _out_proj(self, out: torch.Tensor) -> torch.Tensor:
        y = self.to_out(out)
        if self.pad > 0:
            y = y[..., : self.dim]
        return y

    def _ffn(self, x: torch.Tensor) -> torch.Tensor:
        h = self._norm_pad(x, self.ff_norm_w, self.ff_norm_b, self.ff_norm_eps)
        h = F.gelu(self.fc1(h))
        h = self.fc2(h)
        if self.pad > 0:
            h = h[..., : self.dim]
        return h

    def forward_1frame(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        B, P, _ = x.shape
        h = self._norm_pad(x, self.attn_norm_w, self.attn_norm_b, self.attn_norm_eps)
        qkv = self.to_qkv(h)
        q, k, v = qkv.view(B, P, 3, self.heads, self.dim_head).unbind(dim=2)
        q, k, v = q.transpose(1, 2), k.transpose(1, 2), v.transpose(1, 2)
        with sdpa_kernel(FAST_SDPA_BACKENDS):
            out = F.scaled_dot_product_attention(q, k, v, attn_mask=None, dropout_p=0.0, scale=self.scale)
        out = out.transpose(1, 2).reshape(B, P, self.inner_dim)
        x = x + self._out_proj(out)
        x = x + self._ffn(x)
        return x, k, v

    def forward_cached_f1(self, x1: torch.Tensor, k0: torch.Tensor, v0: torch.Tensor) -> torch.Tensor:
        B, P, _ = x1.shape
        h1 = self._norm_pad(x1, self.attn_norm_w, self.attn_norm_b, self.attn_norm_eps)
        qkv1 = self.to_qkv(h1)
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
        B, L, _ = x.shape
        P = num_patches
        h = self._norm_pad(x, self.attn_norm_w, self.attn_norm_b, self.attn_norm_eps)
        qkv = self.to_qkv(h)
        q, k, v = qkv.view(B, L, 3, self.heads, self.dim_head).unbind(dim=2)
        q, k, v = q.transpose(1, 2), k.transpose(1, 2), v.transpose(1, 2)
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
        B, _, _ = x.shape
        P = num_patches
        x0, x1 = x[:, :P, :], x[:, P:, :]
        h0 = self._norm_pad(x0, self.attn_norm_w, self.attn_norm_b, self.attn_norm_eps)
        kv0 = self.to_kv(h0)
        k0, v0 = kv0.view(B, P, 2, self.heads, self.dim_head).unbind(dim=2)
        h1 = self._norm_pad(x1, self.attn_norm_w, self.attn_norm_b, self.attn_norm_eps)
        qkv1 = self.to_qkv(h1)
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


class FastViTCoreFP8(nn.Module):
    """FP8 accelerated core matching FastViTPredictorCore."""

    def __init__(self, fast_core: FastViTPredictorCore):
        super().__init__()
        self.dim = fast_core.dim
        self.num_patches = fast_core.num_patches
        self.register_buffer("pos_emb_f0", fast_core.pos_emb_f0.detach().clone())
        self.register_buffer("pos_emb_f1", fast_core.pos_emb_f1.detach().clone())
        self.register_buffer("pos_emb_2f", fast_core.pos_emb_2f.detach().clone())
        self.blocks = nn.ModuleList([FastViTBlockFP8(b) for b in fast_core.blocks])
        self.register_buffer("final_norm_w", fast_core.final_norm_w.detach().clone())
        self.register_buffer("final_norm_b", fast_core.final_norm_b.detach().clone())
        self.final_norm_eps = fast_core.final_norm_eps

    def start_calib(self):
        for m in self.modules():
            if isinstance(m, FP8StaticLinear):
                m.start_calib()

    def finish_calib(self, headroom: float = 1.2):
        for m in self.modules():
            if isinstance(m, FP8StaticLinear):
                m.finish_calib(headroom=headroom)

    def step0(self, x0: torch.Tensor) -> Tuple[torch.Tensor, List[torch.Tensor], List[torch.Tensor]]:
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
        x = x1 + self.pos_emb_f1
        for i, blk in enumerate(self.blocks):
            x = blk.forward_cached_f1(x, k0_list[i], v0_list[i])
        return F.layer_norm(x, (self.dim,), self.final_norm_w, self.final_norm_b, self.final_norm_eps)

    def step2_plus(self, x2f: torch.Tensor) -> torch.Tensor:
        x = x2f + self.pos_emb_2f
        nb = len(self.blocks)
        for i in range(nb - 1):
            x = self.blocks[i].forward_2frame_full(x, self.num_patches)
        x1 = self.blocks[nb - 1].forward_2frame_last(x, self.num_patches)
        return F.layer_norm(x1, (self.dim,), self.final_norm_w, self.final_norm_b, self.final_norm_eps)


class FastDinoWMUnrollFP8:
    """Drop-in SM120 FP8 unroll for frozen DINO-WM CEM forward (B=300, no_grad only)."""

    def __init__(
        self,
        wm_model,
        compile_mode: Optional[str] = "default",
        align_to: int = 16,
        use_kv_cache_h1: bool = True,
        calib_headroom: float = 1.2,
    ):
        inner = wm_model.model
        assert inner.pred_type == "dino_wm"
        assert wm_model.ctxt_window == 2
        assert align_to % 16 == 0, "FP8 _scaled_mm requires 16-byte alignment"

        self.wm_model = wm_model
        self.inner = inner
        self.grid_size = int(wm_model.grid_size)
        self.num_patches = self.grid_size * self.grid_size
        self.normalize_reps = bool(wm_model.normalize_reps)
        self.use_kv_cache_h1 = bool(use_kv_cache_h1)
        self.compile_mode = compile_mode
        self.calib_headroom = float(calib_headroom)
        self.is_calibrated = False

        device = next(inner.predictor.parameters()).device
        tmp_bf16_core = FastViTPredictorCore(inner.predictor, num_patches=self.num_patches, align_to=align_to).to(
            device=device
        )
        self.core = FastViTCoreFP8(tmp_bf16_core).to(device=device).eval()
        del tmp_bf16_core

        self._step0 = None
        self._step1_cached = None
        self._step2_plus = None

    def _compile_if_needed(self):
        if self._step0 is not None:
            return
        if self.compile_mode is not None and self.compile_mode != "none":
            self._step0 = torch.compile(self.core.step0, mode=self.compile_mode, dynamic=False)
            self._step1_cached = torch.compile(self.core.step1_cached, mode=self.compile_mode, dynamic=False)
            self._step2_plus = torch.compile(self.core.step2_plus, mode=self.compile_mode, dynamic=False)
        else:
            self._step0 = self.core.step0
            self._step1_cached = self.core.step1_cached
            self._step2_plus = self.core.step2_plus

    @torch.no_grad()
    def calibrate_once(self, z_ctxt, horizon: int = 6, batch_size: int = 300, seed: int = 0):
        """Calibrate activation scales ONCE using synthetic N(0,1) actions (zero val96 tuning)."""
        if self.is_calibrated:
            return
        device = z_ctxt["visual"].device if isinstance(z_ctxt, (TensorDict, dict)) else z_ctxt.device
        gen = torch.Generator(device=device).manual_seed(int(seed))
        synth_acts = torch.randn(
            int(horizon), int(batch_size), int(self.wm_model.action_dim), device=device, generator=gen
        )
        self.core.start_calib()
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            self._run_rollout(
                z_ctxt, synth_acts, self.core.step0, self.core.step1_cached, self.core.step2_plus, return_final_only=True
            )
        self.core.finish_calib(headroom=self.calib_headroom)
        self.is_calibrated = True
        self._compile_if_needed()

    def _run_rollout(self, z_ctxt, act_suffix: torch.Tensor, s0, s1, s2, return_final_only: bool):
        T, B, _ = act_suffix.shape
        is_td = isinstance(z_ctxt, TensorDict)
        if is_td or isinstance(z_ctxt, dict):
            z0_vis = z_ctxt["visual"]
            z0_prop = z_ctxt["proprio"]
        else:
            z0_vis = z_ctxt
            z0_prop = None

        D_v = z0_vis.shape[-1]
        D_p = z0_prop.shape[-1] if z0_prop is not None else 0
        P = self.num_patches

        vis_prev = z0_vis[:, 0].reshape(1, P, D_v).expand(B, P, D_v)
        prop_prev = z0_prop[:, 0].expand(B, P, D_p) if z0_prop is not None else None
        act_feats = self.inner.encode_act(act_suffix.transpose(0, 1).contiguous())

        if not return_final_only:
            vis_history = [vis_prev]
            prop_history = [prop_prev] if prop_prev is not None else None

        x0 = torch.cat([vis_prev, prop_prev, act_feats[:, 0]], dim=-1) if prop_prev is not None else torch.cat([vis_prev, act_feats[:, 0]], dim=-1)
        pred0, ks, vs = s0(x0)
        vis_cur = pred0[..., :D_v]
        if self.normalize_reps:
            vis_cur = F.layer_norm(vis_cur, (D_v,))
        prop_cur = pred0[..., D_v : D_v + D_p] if prop_prev is not None else None

        if not return_final_only:
            vis_history.append(vis_cur)
            if prop_history is not None:
                prop_history.append(prop_cur)

        tok_prev = x0
        for h in range(1, T):
            ah = act_feats[:, h]
            tok_cur = torch.cat([vis_cur, prop_cur, ah], dim=-1) if prop_cur is not None else torch.cat([vis_cur, ah], dim=-1)
            if h == 1 and self.use_kv_cache_h1:
                pred_h = s1(tok_cur, ks, vs)
                ks = None
                vs = None
            else:
                pred_h = s2(torch.cat([tok_prev, tok_cur], dim=1))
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
            vis_out = vis_cur.view(1, B, 1, self.grid_size, self.grid_size, D_v)
            if is_td:
                return TensorDict({"visual": vis_out, "proprio": prop_cur.unsqueeze(0)})
            return vis_out

        vis_all = torch.stack(vis_history, dim=0).view(T + 1, B, 1, self.grid_size, self.grid_size, D_v)
        if is_td:
            return TensorDict({"visual": vis_all, "proprio": torch.stack(prop_history, dim=0)})
        return vis_all

    @torch.no_grad()
    def unroll(self, z_ctxt, act_suffix: torch.Tensor, return_final_only: bool = False, debug: bool = False):
        if not self.is_calibrated:
            self.calibrate_once(z_ctxt, horizon=act_suffix.shape[0], batch_size=act_suffix.shape[1])
        self._compile_if_needed()
        return self._run_rollout(z_ctxt, act_suffix, self._step0, self._step1_cached, self._step2_plus, return_final_only)

    def __call__(self, z_ctxt, act_suffix=None, debug: bool = False):
        return self.unroll(z_ctxt, act_suffix=act_suffix, return_final_only=False, debug=debug)


def get_or_create_fast_fp8_unroll(
    wm_model,
    compile_mode: Optional[str] = "default",
    align_to: int = 16,
    use_kv_cache_h1: bool = True,
    calib_headroom: float = 1.2,
) -> FastDinoWMUnrollFP8:
    """Cache FastDinoWMUnrollFP8 on wm_model so alternating paired arms never recalibrate or recompile."""
    cache = getattr(wm_model, "_fast_fp8_unroll_cache", None)
    if cache is None:
        cache = {}
        setattr(wm_model, "_fast_fp8_unroll_cache", cache)
    key = (compile_mode, int(align_to), bool(use_kv_cache_h1), float(calib_headroom))
    if key not in cache:
        cache[key] = FastDinoWMUnrollFP8(
            wm_model,
            compile_mode=compile_mode,
            align_to=int(align_to),
            use_kv_cache_h1=bool(use_kv_cache_h1),
            calib_headroom=float(calib_headroom),
        )
    return cache[key]
