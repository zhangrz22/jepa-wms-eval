"""Explicit CEM acceleration variants (frozen world model weights, zero mutation to defaults)."""
from contextlib import nullcontext
from typing import Any, Dict, List, Optional

import numpy as np
import torch
from einops import rearrange
from tensordict.tensordict import TensorDict

from evals.simu_env_planning.planning.planning.planner import CEMPlanner, PlanningResult


def _spearman_corr(x: torch.Tensor, y: torch.Tensor) -> float:
    """Fast GPU/CPU Spearman rank correlation without scipy dependency."""
    rx = x.argsort().argsort().float()
    ry = y.argsort().argsort().float()
    rx = rx - rx.mean()
    ry = ry - ry.mean()
    denom = rx.norm() * ry.norm()
    if denom.item() == 0.0:
        return 0.0
    return float((rx * ry).sum().item() / denom.item())


def _to_fp32_enc(z):
    if isinstance(z, TensorDict):
        return TensorDict({k: v.float() for k, v in z.items()}, batch_size=z.batch_size)
    if isinstance(z, dict):
        return {k: v.float() for k, v in z.items()}
    return z.float()


class AdaptiveCEMPlanner(CEMPlanner):
    """Explicit CEM planner supporting diagnostics, adaptive stopping, dynamic N_t,
    age-bounded exact zero-cost partial elite carryover, spread-gated horizon screening,
    and closed-loop warm-start."""

    def __init__(
        self,
        *args,
        exp_cfg: Optional[Dict[str, Any]] = None,
        wm_model: Any = None,
        **kwargs,
    ):
        super().__init__(*args, **kwargs)
        self.exp_cfg = dict(exp_cfg or {})
        self.wm_model = wm_model
        self.last_plan_meta: Dict[str, Any] = {}
        self.reset_episode_state()

    def reset_episode_state(self):
        self._prev_mean = None
        self._has_warm_state = False

    def _autocast_ctx(self):
        dtype_name = self.exp_cfg.get("dtype", "fp32")
        if dtype_name == "bf16":
            return torch.amp.autocast("cuda", dtype=torch.bfloat16)
        if dtype_name == "fp16":
            return torch.amp.autocast("cuda", dtype=torch.float16)
        return nullcontext()

    def _eval_objective_fp32(self, z_pred, actions: torch.Tensor, **kwargs) -> torch.Tensor:
        """Compute L2 reduction in FP32 to avoid BF16/FP16 reduction noise over 256*384 dims."""
        with torch.amp.autocast("cuda", enabled=False):
            return self.objective(_to_fp32_enc(z_pred), actions.float(), **kwargs).float()

    def _compute_num_samples(self, itr: int, std: torch.Tensor) -> int:
        mode = self.exp_cfg.get("sample_mode", "const")
        base_n = int(self.exp_cfg.get("init_samples", self.num_samples))
        min_n = int(self.exp_cfg.get("min_samples", max(self.num_elites * 2, 60)))
        if mode == "const":
            return base_n
        decay_start = int(self.exp_cfg.get("decay_start_iter", 5))
        if itr < decay_start:
            return base_n
        if mode == "linear":
            end_iter = int(self.exp_cfg.get("decay_end_iter", max(self.iterations - 1, decay_start + 1)))
            frac = min(max((itr - decay_start) / max(end_iter - decay_start, 1), 0.0), 1.0)
            n = int(round(base_n + frac * (min_n - base_n)))
            return max(min_n, min(base_n, n))
        if mode == "exp":
            gamma = float(self.exp_cfg.get("sample_decay_gamma", 0.85))
            n = int(round(base_n * (gamma ** (itr - decay_start + 1))))
            n = int(round(n / 10.0) * 10)
            return max(min_n, min(base_n, n))
        if mode == "step":
            schedule = self.exp_cfg.get("sample_steps", [[0, base_n], [6, 150], [12, 80]])
            n = base_n
            for t_thr, n_val in schedule:
                if itr >= int(t_thr):
                    n = int(n_val)
            return max(min_n, n)
        if mode == "std_gate_two_stage":
            # Exact N=base_n until itr >= decay_start AND std_mean <= shrink_std, then static min_n (2 static compiled shapes!)
            shrink_std = float(self.exp_cfg.get("shrink_std", 0.60))
            if float(std.mean().item()) <= shrink_std:
                return min_n
            return base_n
        if mode == "std_scaled":
            std_ref = float(self.exp_cfg.get("std_ref", 0.5))
            power = float(self.exp_cfg.get("std_power", 1.0))
            ratio = min(max(float(std.mean().item()) / max(std_ref, 1e-6), 0.0), 1.0)
            n = int(round(min_n + (base_n - min_n) * (ratio ** power)))
            n = int(round(n / 10.0) * 10)
            return max(min_n, min(base_n, n))
        raise ValueError(f"Unknown sample_mode: {mode}")

    def _eval_full_costs(self, actions: torch.Tensor, z_init, keepdims: bool = False) -> torch.Tensor:
        """Unroll and evaluate objective in FP32, respecting optional eval_chunk_size."""
        n_cur = actions.shape[1]
        chunk_sz = self.exp_cfg.get("eval_chunk_size", None)
        use_fp32_obj = bool(self.exp_cfg.get("fp32_objective", True))
        if chunk_sz is not None and n_cur > int(chunk_sz):
            cs = int(chunk_sz)
            parts = []
            for i in range(0, n_cur, cs):
                act_sub = actions[:, i : i + cs]
                z_sub = self.unroll(z_init, act_suffix=act_sub)
                if use_fp32_obj:
                    c_sub = self._eval_objective_fp32(z_sub, act_sub, keepdims=keepdims)
                else:
                    c_sub = self.objective(z_sub, act_sub, keepdims=keepdims).float()
                parts.append(c_sub)
            return torch.cat(parts, dim=-1)
        z_all = self.unroll(z_init, act_suffix=actions)
        if use_fp32_obj:
            return self._eval_objective_fp32(z_all, actions, keepdims=keepdims)
        return self.objective(z_all, actions, keepdims=keepdims).float()

    def _progressive_cost(self, actions: torch.Tensor, z_init, screen_h: int, screen_keep: int):
        """Zero-redundant two-stage horizon screening: unroll all B to screen_h,
        keep Top-K (always preserving idx 0 = previous mean), then continue to H."""
        T, B, A = actions.shape
        if self.wm_model is None or screen_h <= 0 or screen_h >= T or screen_keep >= B:
            cost = self._eval_full_costs(actions, z_init, keepdims=False)
            return cost, actions, B * T

        wm = self.wm_model
        ctxt_w = wm.ctxt_window
        if isinstance(z_init, (TensorDict, dict)):
            vid_feats = z_init["visual"].expand(B, *z_init["visual"].shape[1:])
            prop_feats = z_init["proprio"].expand(B, *z_init["proprio"].shape[1:])
        else:
            vid_feats = z_init.expand(B, *z_init.shape[1:])
            prop_feats = None

        act_bta = rearrange(actions, "t b ... -> b t ...")
        act_feats_suffix = wm.model.encode_act(act_bta)
        act_feats = None

        # Stage 1: steps 0 .. screen_h - 1 on all B candidates
        for h in range(screen_h):
            new_act = act_feats_suffix[:, h : h + 1]
            act_feats = new_act if h == 0 else torch.cat([act_feats, new_act], dim=1)
            pred_v, _, pred_p = wm.model.forward_pred(
                vid_feats[:, -ctxt_w:],
                act_feats[:, -ctxt_w:],
                prop_feats[:, -ctxt_w:] if prop_feats is not None else None,
            )
            vid_feats = torch.cat([vid_feats, pred_v[:, -1:]], dim=1)
            if prop_feats is not None:
                prop_feats = torch.cat([prop_feats, pred_p[:, -1:]], dim=1)

        if isinstance(z_init, (TensorDict, dict)):
            z_mid = TensorDict(
                {
                    "visual": rearrange(vid_feats[:, -1:], "b t ... -> t b ..."),
                    "proprio": rearrange(prop_feats[:, -1:], "b t ... -> t b ..."),
                }
            )
        else:
            z_mid = rearrange(vid_feats[:, -1:], "b t ... -> t b ...")
        mid_cost = self._eval_objective_fp32(z_mid, actions[:screen_h])

        keep_k = max(self.num_elites, min(screen_keep, B))
        mid_cost_forced = mid_cost.clone()
        mid_cost_forced[0] = -float("inf")
        keep_idx = torch.topk(-mid_cost_forced, k=keep_k, dim=0).indices

        vid_feats = vid_feats[keep_idx]
        if prop_feats is not None:
            prop_feats = prop_feats[keep_idx]
        act_feats = act_feats[keep_idx]
        act_feats_suffix = act_feats_suffix[keep_idx]
        actions_kept = actions[:, keep_idx]

        # Stage 2: steps screen_h .. T - 1 only on keep_k survivors
        for h in range(screen_h, T):
            new_act = act_feats_suffix[:, h : h + 1]
            act_feats = torch.cat([act_feats, new_act], dim=1)
            pred_v, _, pred_p = wm.model.forward_pred(
                vid_feats[:, -ctxt_w:],
                act_feats[:, -ctxt_w:],
                prop_feats[:, -ctxt_w:] if prop_feats is not None else None,
            )
            vid_feats = torch.cat([vid_feats, pred_v[:, -1:]], dim=1)
            if prop_feats is not None:
                prop_feats = torch.cat([prop_feats, pred_p[:, -1:]], dim=1)

        if isinstance(z_init, (TensorDict, dict)):
            z_final = TensorDict(
                {
                    "visual": rearrange(vid_feats, "b t ... -> t b ..."),
                    "proprio": rearrange(prop_feats, "b t ... -> t b ..."),
                }
            )
        else:
            z_final = rearrange(vid_feats, "b t ... -> t b ...")
        final_cost = self._eval_objective_fp32(z_final, actions_kept)
        pred_steps = B * screen_h + keep_k * (T - screen_h)
        return final_cost, actions_kept, pred_steps

    def _should_stop(
        self,
        itr: int,
        std_mean: float,
        std_max: float,
        mean_delta_l2: float,
        rel_elite_improve: float,
        stable_streak: int,
        fresh_elites: int,
    ) -> tuple:
        stop_mode = self.exp_cfg.get("stop_mode", "none")
        if stop_mode == "none":
            return False, 0
        min_iters = int(self.exp_cfg.get("min_iters", 8))
        patience = int(self.exp_cfg.get("patience", 2))
        if (itr + 1) < min_iters:
            return False, 0

        std_tol = float(self.exp_cfg.get("std_tol", 0.10))
        delta_tol = float(self.exp_cfg.get("mean_delta_tol", 0.05))
        cost_tol = float(self.exp_cfg.get("rel_elite_tol", 0.005))

        # Guard against false stagnation when carried elites block all fresh draws while still wide
        if fresh_elites == 0 and std_mean > std_tol:
            return False, 0

        if stop_mode == "std_only":
            cond = std_mean <= std_tol
        elif stop_mode == "delta_only":
            cond = mean_delta_l2 <= delta_tol
        elif stop_mode == "std_and_delta":
            cond = (std_mean <= std_tol) and (mean_delta_l2 <= delta_tol)
        elif stop_mode == "std_and_cost":
            cond = (std_mean <= std_tol) and (rel_elite_improve <= cost_tol)
        elif stop_mode == "delta_and_cost":
            cond = (mean_delta_l2 <= delta_tol) and (rel_elite_improve <= cost_tol)
        elif stop_mode == "all_three":
            cond = (std_mean <= std_tol) and (mean_delta_l2 <= delta_tol) and (rel_elite_improve <= cost_tol)
        elif stop_mode == "std_max_and_delta":
            cond = (std_max <= std_tol) and (mean_delta_l2 <= delta_tol)
        else:
            raise ValueError(f"Unknown stop_mode: {stop_mode}")

        new_streak = (stable_streak + 1) if cond else 0
        return (new_streak >= patience), new_streak

    @torch.no_grad()
    def plan(self, z_init, steps_left=None):
        plan_length = self.horizon if steps_left is None else min(self.horizon, steps_left)
        max_iters = int(self.exp_cfg.get("max_iters", self.iterations))
        diagnostic = bool(self.exp_cfg.get("diagnostic", False))
        skip_mean_unroll = bool(self.exp_cfg.get("skip_mean_unroll", False))
        warm_start = bool(self.exp_cfg.get("warm_start", False))
        keep_elites = int(self.exp_cfg.get("keep_elites", 0))
        keep_max_age = int(self.exp_cfg.get("keep_elites_max_age", 2))
        min_std_floor = float(self.exp_cfg.get("min_std_floor", 0.01 if keep_elites > 0 else 0.0))
        return_best = bool(self.exp_cfg.get("return_best", False))

        # Initialize mean & std (with optional closed-loop warm-start; P1 #3 fix for short final replan)
        if (
            warm_start
            and self._has_warm_state
            and self._prev_mean is not None
            and self.num_act_stepped is not None
            and self._prev_mean.shape[0] > self.num_act_stepped
        ):
            shift = int(self.num_act_stepped)
            mean = torch.zeros(plan_length, self.action_dim, device=self.device)
            rem = min(self._prev_mean.shape[0] - shift, plan_length)
            if rem > 0:
                mean[:rem] = self._prev_mean[shift : shift + rem]
            warm_std = float(self.exp_cfg.get("warm_std_scale", 0.5))
            std = torch.full((plan_length, self.action_dim), self.var_scale, device=self.device)
            if rem > 0:
                std[:rem] = warm_std * self.var_scale
        else:
            mean = torch.zeros(plan_length, self.action_dim, device=self.device)
            std = self.var_scale * torch.ones(plan_length, self.action_dim, device=self.device)

        losses, elite_means, elite_stds = [], [], []
        predicted_best_encs_over_iterations = []
        pred_frames_over_iterations = [] if self.decode_each_iteration else None

        total_candidates = 0
        total_pred_steps = 0
        stable_streak = 0
        stop_reason = "max_iters"
        prev_elite_mean = None
        prev_min_cost = None
        iter_records: List[Dict[str, Any]] = []
        diag_means: List[List[List[float]]] = []
        horizon_corrs: Dict[str, Any] = {}
        diag_corr_iters = set(self.exp_cfg.get("diag_corr_iters", [0, 4, 9, 14, 19, 24]))

        screen_h = self.exp_cfg.get("screen_horizon", None)
        screen_keep = int(self.exp_cfg.get("screen_keep", 100))
        screen_from_iter = int(self.exp_cfg.get("screen_from_iter", 0))
        screen_until_iter = self.exp_cfg.get("screen_until_iter", None)
        screen_min_std = self.exp_cfg.get("screen_min_std", None)

        # Carryover state is always reset at the start of every plan() call (bound strictly to z_init)
        cached_elite_actions = None
        cached_elite_costs = None
        cached_elite_ages = None
        best_action_seq = None
        best_action_cost = float("inf")

        with self._autocast_ctx():
            for itr in range(max_iters):
                cur_std_before = float(std.float().mean().item())
                n_cur = self._compute_num_samples(itr, std)
                actions = mean.unsqueeze(1) + std.unsqueeze(1) * torch.randn(
                    plan_length, n_cur, self.action_dim, device=std.device, generator=self.local_generator
                )
                actions[:, 0, :] = mean
                if self.max_norms is not None:
                    for h in range(plan_length):
                        for dims, maxnorm in zip(self.max_norm_dims, self.max_norms):
                            actions[h, :, dims] = torch.clip(actions[h, :, dims], min=-maxnorm, max=maxnorm)

                use_screen = (
                    (not diagnostic)
                    and (screen_h is not None)
                    and (itr >= screen_from_iter)
                    and (screen_until_iter is None or itr < int(screen_until_iter))
                    and (screen_min_std is None or cur_std_before >= float(screen_min_std))
                    and (screen_keep < n_cur)
                )
                if use_screen:
                    cost_1d, eval_actions, pred_steps = self._progressive_cost(
                        actions, z_init, int(screen_h), screen_keep
                    )
                elif diagnostic and (itr in diag_corr_iters):
                    all_h_costs = self._eval_full_costs(actions, z_init, keepdims=True)  # [H+1, B]
                    cost_1d = all_h_costs[-1]
                    eval_actions = actions
                    pred_steps = n_cur * plan_length

                    top10_final = set(torch.topk(-cost_1d, k=min(10, n_cur)).indices.tolist())
                    best_final = int(cost_1d.argmin().item())
                    h_stats = {}
                    for h_idx in range(1, plan_length):
                        ch = all_h_costs[h_idx]
                        rec = {}
                        for k_keep in (30, 60, 100, 150):
                            if k_keep <= n_cur:
                                topk = set(torch.topk(-ch, k=k_keep).indices.tolist())
                                rec[f"top10_in_{k_keep}"] = len(top10_final & topk) / len(top10_final)
                                rec[f"best_in_{k_keep}"] = int(best_final in topk)
                        rec["spearman"] = _spearman_corr(ch, cost_1d)
                        h_stats[str(h_idx)] = rec
                    horizon_corrs[str(itr)] = h_stats
                else:
                    cost_1d = self._eval_full_costs(actions, z_init, keepdims=False)
                    eval_actions = actions
                    pred_steps = n_cur * plan_length

                cost_1d = cost_1d.float()
                n_fresh = int(cost_1d.shape[0])
                total_candidates += n_cur
                total_pred_steps += pred_steps

                # Age-bounded exact zero-cost partial elite carryover (deduped against mean slot 0)
                if (
                    keep_elites > 0
                    and cached_elite_actions is not None
                    and cached_elite_costs is not None
                    and cached_elite_ages is not None
                ):
                    age_ok = cached_elite_ages < keep_max_age
                    mean_diff = (cached_elite_actions - eval_actions[:, 0:1]).float().pow(2).sum(dim=(0, 2)).sqrt()
                    dedup_ok = mean_diff > 1e-4
                    valid_mask = age_ok & dedup_ok
                    if bool(valid_mask.any().item()):
                        c_act = cached_elite_actions[:, valid_mask]
                        c_cost = cached_elite_costs[valid_mask]
                        c_age = cached_elite_ages[valid_mask] + 1
                        pool_costs = torch.cat([cost_1d, c_cost], dim=0)
                        pool_actions = torch.cat([eval_actions, c_act], dim=1)
                        pool_ages = torch.cat(
                            [torch.zeros(n_fresh, dtype=torch.long, device=cost_1d.device), c_age], dim=0
                        )
                    else:
                        pool_costs = cost_1d
                        pool_actions = eval_actions
                        pool_ages = torch.zeros(n_fresh, dtype=torch.long, device=cost_1d.device)
                else:
                    pool_costs = cost_1d
                    pool_actions = eval_actions
                    pool_ages = torch.zeros(n_fresh, dtype=torch.long, device=cost_1d.device)

                cost = pool_costs.unsqueeze(1)
                min_idx = int(pool_costs.argmin().item())
                min_cost = float(pool_costs[min_idx].item())
                if min_cost < best_action_cost:
                    best_action_cost = min_cost
                    best_action_seq = pool_actions[:, min_idx].detach().clone()

                losses.append(min_cost)
                elite_idxs = torch.topk(-pool_costs, self.num_elites, dim=0).indices
                fresh_elites = int((elite_idxs < n_fresh).sum().item())
                elite_loss = cost[elite_idxs]
                elite_actions = pool_actions[:, elite_idxs]
                elite_ages = pool_ages[elite_idxs]

                if keep_elites > 0:
                    k_carry = min(keep_elites, self.num_elites)
                    # Only cache elites that have not yet hit max_age for next iteration
                    carry_idxs = elite_idxs[:k_carry]
                    cached_elite_actions = pool_actions[:, carry_idxs].detach().clone()
                    cached_elite_costs = pool_costs[carry_idxs].detach().clone()
                    cached_elite_ages = pool_ages[carry_idxs].detach().clone()

                el_mean = float(elite_loss.mean().item())
                el_std = float(elite_loss.std().item())
                elite_means.append(el_mean)
                elite_stds.append(el_std)

                prev_mean_snapshot = mean
                new_mean = torch.mean(elite_actions, dim=1)
                new_std = torch.std(elite_actions, dim=1)
                mean = new_mean * (1 - self.momentum_mean) + mean * self.momentum_mean
                std = new_std * (1 - self.momentum_std) + std * self.momentum_std
                if min_std_floor > 0.0:
                    std = torch.clamp(std, min=min_std_floor)

                need_decode = self.decode_each_iteration and (self.decode_unroll is not None)
                if (not skip_mean_unroll) or need_decode:
                    predicted_best_encs = self.unroll(z_init, act_suffix=mean.unsqueeze(1))
                    predicted_best_encs_over_iterations.append(predicted_best_encs)
                    total_pred_steps += plan_length
                    if need_decode:
                        pred_frames_over_iterations.append(self.decode_unroll(predicted_best_encs))

                mean_delta = (mean - prev_mean_snapshot).float()
                mean_delta_l2 = float(mean_delta.norm().item())
                mean_delta_rms = float(mean_delta.pow(2).mean().sqrt().item())
                mean_delta_max = float(mean_delta.abs().max().item())
                std_mean = float(std.float().mean().item())
                std_max = float(std.float().max().item())
                rel_elite_improve = (
                    (prev_elite_mean - el_mean) / max(abs(prev_elite_mean), 1e-8)
                    if prev_elite_mean is not None
                    else float("inf")
                )
                rel_min_improve = (
                    (prev_min_cost - min_cost) / max(abs(prev_min_cost), 1e-8)
                    if prev_min_cost is not None
                    else float("inf")
                )
                prev_elite_mean = el_mean
                prev_min_cost = min_cost

                if diagnostic or self.exp_cfg.get("log_iters", False):
                    iter_records.append(
                        {
                            "itr": itr,
                            "n_samples": n_cur,
                            "pred_steps": pred_steps,
                            "fresh_elites": fresh_elites,
                            "min_cost": min_cost,
                            "elite_mean": el_mean,
                            "elite_std": el_std,
                            "std_mean": std_mean,
                            "std_max": std_max,
                            "mean_delta_l2": mean_delta_l2,
                            "mean_delta_rms": mean_delta_rms,
                            "mean_delta_max": mean_delta_max,
                            "rel_elite_improve": None if not np.isfinite(rel_elite_improve) else rel_elite_improve,
                            "rel_min_improve": None if not np.isfinite(rel_min_improve) else rel_min_improve,
                        }
                    )
                if diagnostic:
                    diag_means.append(mean[: self.num_act_stepped].detach().float().cpu().tolist())

                should_stop, stable_streak = self._should_stop(
                    itr=itr,
                    std_mean=std_mean,
                    std_max=std_max,
                    mean_delta_l2=mean_delta_l2,
                    rel_elite_improve=rel_elite_improve,
                    stable_streak=stable_streak,
                    fresh_elites=fresh_elites,
                )
                if should_stop:
                    stop_reason = f"early_stop@{itr + 1}"
                    break

        self._prev_mean = mean.detach().float()
        self._has_warm_state = True
        chosen = best_action_seq if (return_best and best_action_seq is not None) else mean
        a = chosen[: self.num_act_stepped].float()
        self.last_plan_meta = {
            "iters_run": itr + 1,
            "max_iters": max_iters,
            "total_candidates": total_candidates,
            "total_pred_steps": total_pred_steps,
            "stop_reason": stop_reason,
            "final_elite_mean": elite_means[-1] if elite_means else None,
            "final_min_cost": losses[-1] if losses else None,
            "final_std_mean": float(std.float().mean().item()),
            "iter_records": iter_records,
            "diag_means": diag_means if diagnostic else None,
            "horizon_corrs": horizon_corrs if diagnostic else None,
        }
        return PlanningResult(
            actions=a,
            losses=torch.tensor(losses).detach().unsqueeze(-1),
            prev_elite_losses_mean=torch.tensor(elite_means).unsqueeze(-1),
            prev_elite_losses_std=torch.tensor(elite_stds).unsqueeze(-1),
            pred_frames_over_iterations=pred_frames_over_iterations,
            predicted_best_encs_over_iterations=predicted_best_encs_over_iterations,
        )


PRESETS: Dict[str, Dict[str, Any]] = {
    "baseline_30": {
        "max_iters": 30,
        "skip_mean_unroll": False,
        "stop_mode": "none",
        "sample_mode": "const",
        "fp32_objective": False,
    },
    "fixed_15": {
        "max_iters": 15,
        "skip_mean_unroll": False,
        "stop_mode": "none",
        "sample_mode": "const",
        "fp32_objective": False,
    },
    "diagnostic_30": {
        "max_iters": 30,
        "skip_mean_unroll": True,
        "stop_mode": "none",
        "sample_mode": "const",
        "diagnostic": True,
        "fp32_objective": True,
    },
    "a_es_std030": {
        "max_iters": 30,
        "skip_mean_unroll": True,
        "stop_mode": "std_only",
        "std_tol": 0.30,
        "min_iters": 8,
        "patience": 2,
        "sample_mode": "const",
        "fp32_objective": False,
    },
    "fp16_fast_a_es_std030": {
        "dtype": "fp16",
        "use_sdpa": True,
        "fast_pred": True,
        "compile_mode": "default",
        "max_iters": 30,
        "skip_mean_unroll": True,
        "stop_mode": "std_only",
        "std_tol": 0.30,
        "min_iters": 8,
        "patience": 2,
        "sample_mode": "const",
        "fp32_objective": True,
    },
    "ace_cem": {
        "max_iters": 30,
        "skip_mean_unroll": True,
        "stop_mode": "std_only",
        "std_tol": 0.30,
        "min_iters": 8,
        "patience": 2,
        "sample_mode": "std_scaled",
        "init_samples": 300,
        "min_samples": 80,
        "decay_start_iter": 2,
        "std_ref": 0.85,
        "std_power": 1.0,
        "keep_elites": 3,
        "keep_elites_max_age": 2,
        "fp32_objective": True,
    },
}
