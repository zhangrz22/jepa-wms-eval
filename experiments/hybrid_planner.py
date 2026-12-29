"""Hybrid CEM + Multi-Start Batched Adam Planner for frozen differentiable World Models (opt-in)."""
import math
import time
from contextlib import nullcontext
from typing import Any, Dict, Optional

import torch
from tensordict.tensordict import TensorDict

from evals.simu_env_planning.planning.planning.planner import CEMPlanner, PlanningResult
from experiments import restart_gate
from research.cem_interventions.policies import temporal_noise


def _to_fp32_enc(z):
    if isinstance(z, TensorDict):
        return TensorDict({k: v.float() for k, v in z.items()}, batch_size=z.batch_size)
    if isinstance(z, dict):
        return {k: v.float() for k, v in z.items()}
    return z.float()


def _detach_enc(z):
    if isinstance(z, TensorDict):
        return TensorDict({k: v.detach() for k, v in z.items()}, batch_size=z.batch_size)
    if isinstance(z, dict):
        return {k: v.detach() for k, v in z.items()}
    return z.detach()


class HybridCEMAdamPlanner(CEMPlanner):
    """Two-phase frozen-WM planner:
      Phase 1: Basin-preserving CEM (fixed C or scale-free adaptive handoff C in [C_min, C_max],
               using the exact same RNG stream as baseline_30).
      Phase 2: Multi-start batched Adam (K trajectories, S_max steps, vectorized per-trajectory
               multi-LR with cosine decay, per-trajectory grad clipping, best-iterate tracking,
               and adaptive relative-improvement early stop) backpropagating through the frozen WM.
    """

    def __init__(
        self,
        *args,
        exp_cfg: Optional[Dict[str, Any]] = None,
        wm_model: Any = None,
        fast_unroll: Any = None,
        cem_unroll: Any = None,
        restart_cem_unroll: Any = None,
        **kwargs,
    ):
        super().__init__(*args, **kwargs)
        self.exp_cfg = dict(exp_cfg or {})
        self.wm_model = wm_model
        self.fast_unroll = fast_unroll
        self.cem_unroll = cem_unroll if cem_unroll is not None else fast_unroll
        self.restart_cem_unroll = restart_cem_unroll if restart_cem_unroll is not None else self.cem_unroll
        self.last_plan_meta: Dict[str, Any] = {}
        self._frozen_checked = False
        self.reset_episode_state()

    def reset_episode_state(self):
        self._prev_mean = None
        self._has_warm_state = False

    def _ensure_model_frozen(self):
        if self._frozen_checked or self.wm_model is None:
            return
        for p in self.wm_model.parameters():
            p.requires_grad_(False)
        if hasattr(self.wm_model, "model"):
            for p in self.wm_model.model.parameters():
                p.requires_grad_(False)
        self._frozen_checked = True

    def _autocast_ctx(self):
        dtype_name = self.exp_cfg.get("dtype", "bf16")
        if dtype_name == "bf16":
            return torch.amp.autocast("cuda", dtype=torch.bfloat16)
        if dtype_name == "fp16":
            return torch.amp.autocast("cuda", dtype=torch.float16)
        return nullcontext()

    def _run_unroll(self, z_init, actions: torch.Tensor, for_cem: bool = False, for_restart_cem: bool = False):
        if for_restart_cem:
            runner = self.restart_cem_unroll
        else:
            runner = self.cem_unroll if for_cem else self.fast_unroll
        if runner is not None:
            use_final = not getattr(self.objective, "sum_all_diffs", False)
            return runner.unroll(z_init, act_suffix=actions, return_final_only=use_final)
        return self.unroll(z_init, act_suffix=actions)

    def _eval_costs(self, z_init, actions: torch.Tensor, fp32_obj: bool, for_restart_cem: bool = False) -> torch.Tensor:
        n_cur = actions.shape[1]
        chunk_sz = self.exp_cfg.get("eval_chunk_size", None)
        if chunk_sz is not None and n_cur > int(chunk_sz):
            cs = int(chunk_sz)
            parts = []
            for i in range(0, n_cur, cs):
                act_sub = actions[:, i : i + cs]
                z_sub = self._run_unroll(z_init, act_sub, for_cem=True, for_restart_cem=for_restart_cem)
                if fp32_obj:
                    with torch.amp.autocast("cuda", enabled=False):
                        c_sub = self.objective(_to_fp32_enc(z_sub), act_sub.float(), keepdims=False).float()
                else:
                    c_sub = self.objective(z_sub, act_sub, keepdims=False).float()
                parts.append(c_sub)
            return torch.cat(parts, dim=-1)
        z_pred = self._run_unroll(z_init, actions, for_cem=True, for_restart_cem=for_restart_cem)
        if fp32_obj:
            with torch.amp.autocast("cuda", enabled=False):
                return self.objective(_to_fp32_enc(z_pred), actions.float(), keepdims=False).float()
        return self.objective(z_pred, actions, keepdims=False).float()

    def _cem_noise(self, length, count, device):
        # Flattened actions are (frame, control). Only CEM shares a draw across
        # frames. Adam still has one variable per primitive action.
        repeat = int(self.exp_cfg.get("cem_action_repeat", 1))
        if repeat < 1 or self.action_dim % repeat:
            raise ValueError("cem_action_repeat must divide the flattened action dimension")
        block = int(self.exp_cfg.get("cem_correlated_block", 1))
        if block < 1 or self.action_dim % block or (block > 1 and repeat > 1):
            raise ValueError("correlated blocks must divide action_dim and cannot be combined with repetition")
        frames = self.exp_cfg.get("cem_spectral_frames")
        if frames is not None:
            if frames < 1 or self.action_dim % frames or repeat != 1 or block != 1:
                raise ValueError("spectral sampling requires unshared physical actions")
            # Use the same innovations as the independent control at equal width.
            raw = torch.randn(length, count, self.action_dim, device=device, generator=self.local_generator)
            if self.exp_cfg.get("elite_spectrum"):
                from research.adaptive_spectrum.spectrum import sample
                if frames != 5:
                    raise ValueError("Elite feedback requires five physical steps per action")
                self._innovations = raw
                if self._feedback_power is not None:
                    return sample(raw, self._feedback_power)
            physical = raw.transpose(0, 1).reshape(count, length * frames, -1)
            return temporal_noise(physical).reshape(count, length, self.action_dim).transpose(0, 1)
        noise = torch.randn(length, count, self.action_dim // repeat,
                            device=device, generator=self.local_generator)
        if block > 1:
            # Square root of (I + 11^T)/2. Each primitive keeps unit variance,
            # with correlation 1/2 inside the block. The independent directions
            # retain half their variance and no extra random draws are needed.
            z = noise.view(length, count, block, -1)
            shared = z.mean(dim=2, keepdim=True)
            return ((z + (math.sqrt(block + 1) - 1) * shared) / math.sqrt(2)).view_as(noise)
        return noise.repeat(1, 1, repeat) if repeat > 1 else noise

    def _update_spectrum(self, scores, k):
        from research.adaptive_spectrum.elite import update
        from research.adaptive_spectrum.spectrum import prior

        power = self._feedback_power
        if power is None:
            power = prior(self._innovations.shape[0] * 5, scores.device)
        self._feedback_power = update(self._innovations, scores.flatten(), power, k)
        self._feedback_count += 1

    def _clip_max_norms_(self, actions: torch.Tensor):
        if getattr(self, "action_bounds", None) is not None:
            actions.clamp_(*self.action_bounds)
        if self.max_norms is not None:
            T = actions.shape[0]
            for h in range(T):
                for dims, maxnorm in zip(self.max_norm_dims, self.max_norms):
                    actions[h, :, dims] = actions[h, :, dims].clamp(min=-maxnorm, max=maxnorm)

    def _build_adam_starts_and_lrs(
        self,
        mean: torch.Tensor,
        std: torch.Tensor,
        last_samples: Optional[torch.Tensor],
        last_costs: Optional[torch.Tensor],
        best_action: Optional[torch.Tensor],
        plan_length: int,
        adam_k: int,
        cfg: Dict[str, Any],
        device: torch.device,
    ):
        """Construct K starting trajectories [T, K, A] and per-trajectory base LRs [1, K, 1]."""
        init_mode = str(cfg.get("adam_init_mode", "standard"))
        adam_lr = float(cfg.get("adam_lr", 0.04))

        if last_samples is None or last_costs is None:
            init_acts = torch.randn(
                plan_length, adam_k, self.action_dim, device=device, generator=self.local_generator
            )
            lr_vec = torch.full((1, adam_k, 1), adam_lr, device=device, dtype=torch.float32)
            return init_acts, lr_vec

        if init_mode == "tri_lr" and adam_k in (8, 12):
            lr_low = float(cfg.get("dual_lr_low", 0.020))
            lr_mid = float(cfg.get("dual_lr_mid", 0.040))
            lr_high = float(cfg.get("dual_lr_high", 0.065))
            if adam_k == 12:
                # [mean, e1, e2] x 3 LRs = 9 + [e3, e4, e5(or best)] at [mid, high, mid] = 3
                top5_idx = torch.topk(-last_costs, k=min(5, last_costs.shape[0])).indices
                e_top = last_samples[:, top5_idx].detach().float()  # [T, 5, A]
                core3 = torch.cat([mean.detach().float().unsqueeze(1), e_top[:, :2]], dim=1)  # [T, 3, A]
                rest3 = e_top[:, 2:5].clone()
                if best_action is not None and bool(cfg.get("carry_early_best", True)):
                    rest3[:, -1] = best_action
                init_acts = torch.cat([core3, core3.clone(), core3.clone(), rest3], dim=1)  # [T, 12, A]
                lrs = [lr_low] * 3 + [lr_mid] * 3 + [lr_high] * 3 + [lr_mid, lr_high, lr_mid]
            else:  # adam_k == 8
                # [mean, e1] x 3 LRs = 6 + [e2, e3(or best)] at [mid, high] = 2
                top3_idx = torch.topk(-last_costs, k=min(3, last_costs.shape[0])).indices
                e_top = last_samples[:, top3_idx].detach().float()  # [T, 3, A]
                core2 = torch.cat([mean.detach().float().unsqueeze(1), e_top[:, :1]], dim=1)  # [T, 2, A]
                rest2 = e_top[:, 1:3].clone()
                if best_action is not None and bool(cfg.get("carry_early_best", True)):
                    rest2[:, -1] = best_action
                init_acts = torch.cat([core2, core2.clone(), core2.clone(), rest2], dim=1)  # [T, 8, A]
                lrs = [lr_low] * 2 + [lr_mid] * 2 + [lr_high] * 2 + [lr_mid, lr_high]
            lr_vec = torch.tensor(lrs, device=device, dtype=torch.float32).view(1, adam_k, 1)
            return init_acts, lr_vec

        if init_mode == "dual_lr" and adam_k == 16:
            # 12 unique starts: [mean] + top-11 elites from last CEM iter
            # Slots 0..3 : [mean, e1, e2, e3] at lr_low  (zero overshoot in tight basins)
            # Slots 4..7 : [mean, e1, e2, e3] at lr_high (fast traversal in wide basins)
            # Slots 8..15: [e4..e11]          at lr_mid  (balanced diverse basin coverage)
            lr_low = float(cfg.get("dual_lr_low", 0.025))
            lr_mid = float(cfg.get("dual_lr_mid", 0.04))
            lr_high = float(cfg.get("dual_lr_high", 0.05))
            top11_idx = torch.topk(-last_costs, k=min(11, last_costs.shape[0])).indices
            e_top = last_samples[:, top11_idx].detach().float()  # [T, 11, A]
            core4 = torch.cat([mean.detach().float().unsqueeze(1), e_top[:, :3]], dim=1)  # [T, 4, A]
            rest8 = e_top[:, 3:11]  # [T, 8, A]
            init_acts = torch.cat([core4, core4.clone(), rest8], dim=1)  # [T, 16, A]
            if best_action is not None:
                # Preserve overall best CEM action in the last slot if it came from an earlier iter
                init_acts[:, 15] = best_action
            lrs = [lr_low] * 4 + [lr_high] * 4 + [lr_mid] * 8
            lr_vec = torch.tensor(lrs, device=device, dtype=torch.float32).view(1, 16, 1)
            return init_acts, lr_vec

        # Standard mode: [mean] + top-(K-1) from last CEM iter, uniform lr
        k_from_cem = max(adam_k - 1, 0)
        if k_from_cem > 0:
            topk_idx = torch.topk(-last_costs, k=min(k_from_cem, last_costs.shape[0])).indices
            init_acts = torch.cat([mean.detach().float().unsqueeze(1), last_samples[:, topk_idx].detach().float()], dim=1)
        else:
            init_acts = mean.detach().float().unsqueeze(1)
        if best_action is not None and adam_k >= 2:
            init_acts[:, -1] = best_action
        if init_acts.shape[1] < adam_k:
            extra = mean.detach().float().unsqueeze(1) + std.detach().float().unsqueeze(1) * torch.randn(
                plan_length, adam_k - init_acts.shape[1], self.action_dim, device=device, generator=self.local_generator
            )
            init_acts = torch.cat([init_acts, extra], dim=1)
        lr_vec = torch.full((1, adam_k, 1), adam_lr, device=device, dtype=torch.float32)
        return init_acts, lr_vec

    def plan(
        self,
        z_init: torch.Tensor,
        steps_left: Optional[int] = None,
        eval_mode: bool = False,
        **kwargs,
    ) -> PlanningResult:
        if self.exp_cfg.get("retry_v31"):
            return self._plan_with_retry(z_init, steps_left)
        return self._plan_once(z_init, steps_left)

    def _plan_with_retry(self, z_init, steps_left):
        """Cold plans only. A cheap proposal may invoke the original v3.1 search."""
        cfg = self.exp_cfg
        if cfg.get("warm_start") or cfg.get("restart_plateau_ratio"):
            raise ValueError("the proposal must be cold and have its own restart disabled")
        initial_rng = self.local_generator.get_state()
        proposal = self._plan_once(z_init, steps_left)
        first = self.last_plan_meta
        cost = first["final_min_cost"]
        limit = cfg.get("retry_cost_limit")
        if limit is None:
            limit = cfg["retry_ratio"] * first["iter0_min_cost"]
        first.update(proposal_cost=cost, retry_threshold=limit, did_retry=False, retry_won=False,
                     retry_cem_iters=0, retry_adam_steps=0)
        if cost <= limit:
            return proposal

        # Replay the same full search as the reference, independent of how
        # many samples the proposal consumed. Both passes are inside act().
        proposal_mean = self._prev_mean
        self.local_generator.set_state(initial_rng)
        self.reset_episode_state()
        self.exp_cfg = HYBRID_PRESETS["fp16_v31_K8_S10_restart"]
        try:
            backup = self._plan_once(z_init, steps_left)
        finally:
            self.exp_cfg = cfg
        second = self.last_plan_meta
        won = second["final_min_cost"] < cost
        if not won:
            self._prev_mean = proposal_mean
        for key in ("iters_run", "max_iters", "total_candidates", "total_pred_steps", "cem_iters",
                    "adam_steps_run", "cem_time_s", "adam_time_s"):
            first[key] += second[key]
        first.update(did_retry=True, retry_won=won, retry_cost=second["final_min_cost"],
                     retry_cem_iters=second["cem_iters"], retry_adam_steps=second["adam_steps_run"],
                     retry_first_min=second["iter0_min_cost"], did_restart=second["did_restart"],
                     restart_improved=second["restart_improved"], final_min_cost=min(cost, second["final_min_cost"]),
                     stop_reason="retry_v31_won" if won else "retry_kept_proposal")
        self.last_plan_meta = first
        return backup if won else proposal

    def _plan_once(self, z_init, steps_left):
        cfg = self.exp_cfg
        # Opt-in diagnostic only. Hold detached winners by reference since each
        # improvement allocates a new tensor. Never alter the update schedule.
        trace = cfg.get("branch_trace")
        gate = cfg.get("restart_gate")
        gate_values = None
        rescue_cfg = cfg.get("before_restart")
        rescue_rng = self.local_generator.get_state() if rescue_cfg else None
        rescue = None
        rescue_improved = False
        plan_length = int(min(self.horizon, steps_left)) if steps_left is not None else int(self.horizon)
        cem_iters_fixed = int(cfg.get("cem_iters", 4))
        cem_iters_min = int(cfg.get("cem_iters_min", cem_iters_fixed))
        cem_iters_max = int(cfg.get("cem_iters_max", cem_iters_fixed))
        handoff_std = cfg.get("handoff_std", None)
        handoff_rel_imp = cfg.get("handoff_rel_imp", None)
        elite_ratio = cfg.get("handoff_elite_ratio")
        best_ratio = cfg.get("handoff_best_ratio")
        gate_min = int(cfg.get("handoff_elite_min", cem_iters_min))
        gate_rank = cfg.get("handoff_elite_rank")
        gate_mean = bool(cfg.get("handoff_require_mean", False))
        elite_handoff = False
        record_rounds = int(cfg.get("cem_record_patience", 0))
        record_updates = int(cfg.get("adam_record_patience", 0))
        remaining_refine = cfg.get("adam_remaining", False)
        median_restart = cfg.get("median_restart", False)
        unsupported = 0
        initial_median = None

        cem_samples = int(cfg.get("cem_samples", self.num_samples))
        cem_elites = int(cfg.get("cem_elites", self.num_elites))
        reuse_fraction = cfg.get("cem_reuse_fraction", 0.0)
        cached_candidates = 0
        adam_k = int(cfg.get("adam_k", 16))
        adam_steps = int(cfg.get("adam_steps", 14))
        # A fixed exit for matched-prefix controls. Keep the cosine schedule
        # tied to the original horizon, including when stopping at step zero.
        adam_cut = cfg.get("adam_cut")
        midpoint_limit = cfg.get("midpoint_limit")
        midpoint_ratio = None
        adam_lr_min_ratio = float(cfg.get("adam_lr_min_ratio", 0.1))
        adam_beta1 = float(cfg.get("adam_beta1", 0.9))
        adam_beta2 = float(cfg.get("adam_beta2", 0.99))
        adam_eps = float(cfg.get("adam_eps", 1e-8))
        adam_grad_clip = float(cfg.get("adam_grad_clip", 5.0))
        loss_scale = float(cfg.get("adam_loss_scale", 1.0))
        if not math.isfinite(loss_scale) or loss_scale <= 0:
            raise ValueError("adam_loss_scale must be finite and positive")
        adam_early_stop = bool(cfg.get("adam_early_stop", False))
        adam_target = cfg.get("adam_target_ratio")
        adam_min_steps = int(cfg.get("adam_min_steps", 6))
        adam_rel_tol = float(cfg.get("adam_rel_tol", 0.005))
        adam_patience = int(cfg.get("adam_patience", 2))
        trust_region_sigma = cfg.get("trust_region_sigma", None)
        output_mode = str(cfg.get("output_mode", "best"))
        softmin_temp = float(cfg.get("softmin_temp", 0.01))
        cem_fp32_obj = bool(cfg.get("fp32_objective", False))

        device = z_init["visual"].device if isinstance(z_init, (TensorDict, dict)) else z_init.device
        mean = torch.zeros(plan_length, self.action_dim, device=device)
        std = torch.ones(plan_length, self.action_dim, device=device) * float(self.var_scale)

        used_warm_start = False
        if (
            bool(cfg.get("warm_start", False))
            and self._has_warm_state
            and self._prev_mean is not None
            and self.num_act_stepped is not None
            and self._prev_mean.shape[0] > self.num_act_stepped
        ):
            shift = int(self.num_act_stepped)
            rem = min(int(self._prev_mean.shape[0]) - shift, plan_length)
            if rem > 0:
                mean[:rem] = self._prev_mean[shift : shift + rem].to(device=device, dtype=mean.dtype)
                std[:rem] = float(cfg.get("warm_std_scale", 0.5)) * float(self.var_scale)
                used_warm_start = True
                cem_iters_min = int(cfg.get("warm_cem_iters_min", cem_iters_min))
                cem_iters_max = int(cfg.get("warm_cem_iters_max", cem_iters_max))

        losses = []
        elite_means = []
        elite_stds = []
        total_candidates = 0
        total_pred_steps = 0

        best_cost = float("inf")
        best_action: Optional[torch.Tensor] = None
        last_samples = None
        last_costs = None
        cem_iters_run = 0
        prev_cem_best = float("inf")
        iter0_min_cost = None
        self._feedback_power = None
        self._feedback_count = 0
        feedback = cfg.get("elite_spectrum", False)

        # === Phase 1: Basin-Preserving CEM (fixed or adaptive handoff) ===
        t_cem0 = time.perf_counter()
        with torch.no_grad(), self._autocast_ctx():
            post_start = cfg.get("cem_post_iter_start", None)
            post_samples = cfg.get("cem_post_iter_samples", None)
            for itr in range(cem_iters_max):
                reduced = post_start is not None and post_samples is not None and itr >= int(post_start)
                n_cur = int(post_samples) if reduced else cem_samples
                keep = int(cfg.get("cem_post_iter_elites", cem_elites)) if reduced else cem_elites
                reuse = int(keep * reuse_fraction)
                if feedback and itr:
                    self._update_spectrum(last_costs, cem_elites)
                actions = mean.unsqueeze(1) + std.unsqueeze(1) * self._cem_noise(
                    plan_length, n_cur, device
                )
                actions[:, 0, :] = mean
                self._clip_max_norms_(actions)

                cost_1d = self._eval_costs(z_init, actions, fp32_obj=cem_fp32_obj)
                total_candidates += n_cur
                total_pred_steps += n_cur * plan_length

                min_idx = int(cost_1d.argmin().item())
                min_cost = float(cost_1d[min_idx].item())
                if itr == 0:
                    iter0_min_cost = min_cost
                    if trace is not None:
                        trace["pool"] = cost_1d.detach().clone()
                    if median_restart:
                        initial_median = float(cost_1d.median().item())
                if min_cost < best_cost:
                    best_cost = min_cost
                    best_action = actions[:, min_idx].detach().float().clone()

                # Only the primary search shares scores. Restarts and new observations start cold.
                if itr and reuse:
                    actions = torch.cat((actions, elites[:, :reuse]), dim=1)
                    cost_1d = torch.cat((cost_1d, elite_costs[:reuse]))
                    cached_candidates += cost_1d.numel() - n_cur
                elites_idx = torch.topk(-cost_1d, k=min(keep, n_cur)).indices
                elites = actions[:, elites_idx]
                elite_costs = cost_1d[elites_idx]

                new_mean = elites.mean(dim=1)
                new_std = elites.std(dim=1)
                m_mean = float(getattr(self, "momentum_mean", 0.0) or 0.0)
                m_std = float(getattr(self, "momentum_std", 0.0) or 0.0)
                mean = (1.0 - m_mean) * new_mean + m_mean * mean if (itr > 0 and m_mean > 0.0) else new_mean
                std = (1.0 - m_std) * new_std + m_std * std if (itr > 0 and m_std > 0.0) else new_std

                losses.append(min_cost)
                elite_means.append(float(elite_costs.mean().item()))
                elite_stds.append(float(elite_costs.std().item()))
                last_samples = actions
                last_costs = cost_1d
                cem_iters_run = itr + 1

                if record_rounds:
                    # Three distinct sampled starts feed our eight-lane Adam. Continue
                    # while the fresh pool can replace all three below the previous record.
                    if itr:
                        third = float(elite_costs[2].item())
                        unsupported = 0 if third < prev_cem_best else unsupported + 1
                        if unsupported >= record_rounds:
                            elite_handoff = True
                            break
                    prev_cem_best = best_cost
                    continue

                # Scale-free adaptive handoff check
                if cem_iters_run >= cem_iters_min and cem_iters_run < cem_iters_max:
                    cur_std = float(std.float().mean().item())
                    rel_imp = (
                        (prev_cem_best - best_cost) / max(abs(prev_cem_best), 1e-8)
                        if math.isfinite(prev_cem_best)
                        else 1.0
                    )
                    std_ok = (handoff_std is None) or (cur_std <= float(handoff_std))
                    imp_ok = (handoff_rel_imp is None) or (rel_imp <= float(handoff_rel_imp))
                    if std_ok and imp_ok:
                        break
                if (elite_ratio is not None and iter0_min_cost > 0 and not used_warm_start
                        and gate_min <= cem_iters_run < cem_iters_max):
                    # topk sorts by increasing cost here. Slot zero scored the
                    # incoming mean, not the updated mean that seeds Adam.
                    if gate_rank is not None and not 1 <= gate_rank <= len(elite_costs):
                        raise ValueError("handoff_elite_rank must index the retained samples")
                    # Previously scored actions may seed Adam but cannot satisfy the rank gate.
                    if itr and reuse:
                        rank = gate_rank or len(elite_costs)
                        score = cost_1d[:n_cur].topk(rank, largest=False).values[-1]
                    else:
                        score = elite_costs.max() if gate_rank is None else elite_costs[gate_rank - 1]
                    if gate_mean:
                        score = torch.maximum(score, cost_1d[0])
                    # The relaxed support threshold still requires one fresh plan at the full target.
                    if ((best_ratio is None or min_cost <= best_ratio * iter0_min_cost)
                            and float(score.item()) <= float(elite_ratio) * iter0_min_cost):
                        elite_handoff = True
                        break
                prev_cem_best = best_cost

        cem_time_s = time.perf_counter() - t_cem0
        cem_best_cost = best_cost
        cem_std_mean = float(std.float().mean().item())

        # === Phase 2: Vectorized Multi-Start Batched Adam (supports per-trajectory LRs) ===
        t_adam0 = time.perf_counter()
        adam_steps_run = 0
        stop_reason = f"hybrid_C{cem_iters_run}_K{adam_k}_S{adam_steps}"

        if adam_steps > 0 and adam_k > 0:
            self._ensure_model_frozen()
            z_init_det = _detach_enc(z_init)

            init_acts, base_lr_vec = self._build_adam_starts_and_lrs(
                mean=mean,
                std=std,
                last_samples=last_samples,
                last_costs=last_costs,
                best_action=best_action,
                plan_length=plan_length,
                adam_k=adam_k,
                cfg=dict(cfg, carry_early_best=True) if record_rounds and best_cost < min_cost else cfg,
                device=device,
            )

            cem_mean_ref = mean.detach().float().unsqueeze(1)
            cem_std_ref = std.detach().float().clamp(min=0.05).unsqueeze(1)

            act_opt = init_acts.detach().float().clone().requires_grad_(True)
            exp_avg = torch.zeros_like(act_opt)
            exp_avg_sq = torch.zeros_like(act_opt)

            # When Phase 1 used FP8 (different unroll), reset best_cost so Phase 2 selects strictly in exact BF16
            # (step=0 evaluates all K starts including cem_mean & best_cem_action in exact BF16!)
            if (self.cem_unroll is not self.fast_unroll) or (not cem_fp32_obj):
                best_cost = float("inf")
            prev_best = best_cost
            stale_streak = 0
            final_costs = None
            step0_min_cost = None
            # Slots seeded from CEM_mean: in tri_lr K=8 -> [0, 2, 4]; K=12 -> [0, 3, 6]; else [0]
            if str(cfg.get("adam_init_mode", "standard")) == "tri_lr" and adam_k == 8:
                mean_slots = [0, 2, 4]
            elif str(cfg.get("adam_init_mode", "standard")) == "tri_lr" and adam_k == 12:
                mean_slots = [0, 3, 6]
            else:
                mean_slots = [0]
            slot0_best_cost = float("inf")
            slot0_best_action = None
            last_gain = 0

            for step in range(adam_steps + 1):
                need_grad = step < adam_steps
                with (torch.enable_grad() if need_grad else torch.no_grad()):
                    with self._autocast_ctx():
                        z_pred = self._run_unroll(z_init_det, act_opt)
                    with torch.amp.autocast("cuda", enabled=False):
                        costs = self.objective(_to_fp32_enc(z_pred), act_opt, keepdims=False).float()

                    total_candidates += adam_k
                    total_pred_steps += adam_k * plan_length

                    costs_det = costs.detach()
                    step_min_idx = int(costs_det.argmin().item())
                    step_min = float(costs_det[step_min_idx].item())
                    final_costs = costs_det

                    if step == 0:
                        step0_min_cost = step_min
                    prior_mean_cost = slot0_best_cost
                    if step_min < best_cost:
                        best_cost = step_min
                        best_action = act_opt[:, step_min_idx].detach().float().clone()
                    for ms in mean_slots:
                        mc = float(costs_det[ms].item())
                        if mc < slot0_best_cost:
                            slot0_best_cost = mc
                            slot0_best_action = act_opt[:, ms].detach().float().clone()

                    losses.append(step_min)
                    elite_means.append(float(costs_det.mean().item()))
                    elite_stds.append(float(costs_det.std().item()))

                    if trace is not None:
                        trace["steps"].append((time.perf_counter(), best_cost, best_action,
                                               slot0_best_cost, slot0_best_action, costs_det.clone()))
                    if not need_grad:
                        break
                    if step == adam_cut:
                        stop_reason = f"adam_cut_at_{step}"
                        break
                    if midpoint_limit is not None and step == adam_steps // 2 and iter0_min_cost > 0:
                        # The neighborhood check returns either this winner
                        # or the global best, which costs at most as much.
                        midpoint_ratio = slot0_best_cost / iter0_min_cost
                        if midpoint_ratio < midpoint_limit:
                            stop_reason = f"adam_midpoint_at_{step}"
                            break

                    if remaining_refine:
                        # The neighborhood check can return either the global or
                        # mean-seeded winner. Protect improvements in both records.
                        if best_cost < prev_best or slot0_best_cost < prior_mean_cost:
                            last_gain = step
                        if best_cost < step0_min_cost and step - last_gain >= adam_steps - step:
                            stop_reason = f"adam_remaining_at_{step}"
                            break
                    elif record_updates:
                        stale_streak = 0 if step == 0 or best_cost < prev_best else stale_streak + 1
                        if stale_streak >= record_updates:
                            stop_reason = f"adam_stalled_at_{step}"
                            break
                    elif (adam_early_stop and step >= adam_min_steps and
                            (adam_target is None or best_cost <= adam_target * iter0_min_cost)):
                        rel_imp = (prev_best - best_cost) / max(abs(prev_best), 1e-8)
                        if rel_imp < adam_rel_tol:
                            stale_streak += 1
                            if stale_streak >= adam_patience:
                                stop_reason = f"hybrid_C{cem_iters_run}_es@{step}"
                                break
                        else:
                            stale_streak = 0
                    prev_best = best_cost

                    if act_opt.grad is not None:
                        act_opt.grad = None
                    # Preserve the unscaled objective and Adam update. Only the
                    # backward signal travelling through the predictor is scaled.
                    loss = costs.sum()
                    (loss if loss_scale == 1 else loss * loss_scale).backward()
                    adam_steps_run += 1

                    # Vectorized per-trajectory Adam step with per-trajectory grad clip & cosine LR
                    with torch.no_grad():
                        g = act_opt.grad
                        if loss_scale != 1:
                            g.div_(loss_scale)
                        if step == 0 and cfg.get("record_gradient"):
                            first_grad = g.detach().clone()
                        if adam_grad_clip > 0.0:
                            gn = g.norm(dim=(0, 2), keepdim=True).clamp(min=1e-8)
                            g = g * (adam_grad_clip / gn).clamp(max=1.0)

                        t_idx = step + 1
                        exp_avg.mul_(adam_beta1).add_(g, alpha=1.0 - adam_beta1)
                        exp_avg_sq.mul_(adam_beta2).addcmul_(g, g, value=1.0 - adam_beta2)

                        bc1 = 1.0 - (adam_beta1 ** t_idx)
                        bc2 = 1.0 - (adam_beta2 ** t_idx)
                        m_hat = exp_avg / bc1
                        v_hat = exp_avg_sq / bc2

                        frac = step / max(adam_steps - 1, 1)
                        cos_mult = adam_lr_min_ratio + 0.5 * (1.0 - adam_lr_min_ratio) * (1.0 + math.cos(math.pi * frac))
                        step_lr = base_lr_vec * cos_mult  # [1, K, 1]

                        act_opt.sub_(step_lr * m_hat / (v_hat.sqrt() + adam_eps))
                        self._clip_max_norms_(act_opt)
                        if trust_region_sigma is not None and float(trust_region_sigma) > 0.0:
                            lo = cem_mean_ref - float(trust_region_sigma) * cem_std_ref
                            hi = cem_mean_ref + float(trust_region_sigma) * cem_std_ref
                            act_opt.clamp_(min=lo, max=hi)

            if output_mode == "softmin_top3" and final_costs is not None and adam_k >= 3:
                top3_vals, top3_idx = torch.topk(-final_costs, k=3)
                w = torch.softmax(top3_vals / max(softmin_temp, 1e-6), dim=0).view(1, 3, 1)
                best_action = (act_opt[:, top3_idx].detach().float() * w).sum(dim=1)

            # V3 Safeguard 1: Scale-free Adam-stall plateau fallback -> resume N=96 CEM until std <= 0.30
            fallback_rel_drop = float(cfg.get("adam_fallback_rel_drop", 0.0))
            did_fallback = False
            if fallback_rel_drop > 0.0 and step0_min_cost is not None:
                rel_adam_drop = (step0_min_cost - best_cost) / max(abs(step0_min_cost), 1e-8)
                if rel_adam_drop < fallback_rel_drop:
                    did_fallback = True
                    fb_n = int(cfg.get("fallback_cem_n", 96))
                    fb_std_tol = float(cfg.get("fallback_std_tol", 0.30))
                    fb_patience = int(cfg.get("fallback_patience", 2))
                    fb_max_total = int(cfg.get("fallback_max_cem_iters", 30))
                    fb_streak = 0
                    with torch.no_grad(), self._autocast_ctx():
                        while cem_iters_run < fb_max_total:
                            fb_acts = mean.unsqueeze(1) + std.unsqueeze(1) * torch.randn(
                                plan_length, fb_n, self.action_dim, device=device, generator=self.local_generator
                            )
                            fb_acts[:, 0, :] = mean
                            self._clip_max_norms_(fb_acts)
                            fb_costs = self._eval_costs(z_init, fb_acts, fp32_obj=cem_fp32_obj)
                            total_candidates += fb_n
                            total_pred_steps += fb_n * plan_length
                            fb_el_idx = torch.topk(-fb_costs, k=min(self.num_elites, fb_n)).indices
                            fb_el = fb_acts[:, fb_el_idx]
                            fb_new_mean = fb_el.mean(dim=1)
                            fb_new_std = fb_el.std(dim=1)
                            m_mean = float(getattr(self, "momentum_mean", 0.0) or 0.0)
                            m_std = float(getattr(self, "momentum_std", 0.0) or 0.0)
                            mean = (1.0 - m_mean) * fb_new_mean + m_mean * mean if m_mean > 0.0 else fb_new_mean
                            std = (1.0 - m_std) * fb_new_std + m_std * std if m_std > 0.0 else fb_new_std
                            cem_iters_run += 1
                            fb_min = float(fb_costs.min().item())
                            losses.append(fb_min)
                            elite_means.append(float(fb_costs[fb_el_idx].mean().item()))
                            elite_stds.append(float(fb_costs[fb_el_idx].std().item()))
                            if float(std.float().mean().item()) <= fb_std_tol:
                                fb_streak += 1
                                if fb_streak >= fb_patience:
                                    break
                            else:
                                fb_streak = 0
                    best_action = mean.detach().float().clone()
                    best_cost = float(elite_means[-1])
                    cem_std_mean = float(std.float().mean().item())
                    stop_reason = f"hybrid_v3_fb_C{cem_iters_run}"

            # V3 Safeguard 2: 12ms B=8 neighborhood smoothness check to reject sharp ViT hallucination spikes
            smooth_sigma = float(cfg.get("smooth_check_sigma", 0.0))
            if (not did_fallback) and smooth_sigma > 0.0 and best_action is not None and slot0_best_action is not None:
                smooth_k = int(cfg.get("smooth_check_k", adam_k))
                with torch.no_grad():
                    noise = torch.randn(
                        plan_length, smooth_k, self.action_dim, device=device, generator=self.local_generator
                    ) * smooth_sigma
                    neigh_acts = best_action.unsqueeze(1) + noise
                    self._clip_max_norms_(neigh_acts)
                    with self._autocast_ctx():
                        z_neigh = self._run_unroll(z_init_det, neigh_acts, for_cem=False)
                    with torch.amp.autocast("cuda", enabled=False):
                        neigh_costs = self.objective(_to_fp32_enc(z_neigh), neigh_acts.float(), keepdims=False).float()
                    total_candidates += smooth_k
                    total_pred_steps += smooth_k * plan_length
                    neighborhood = float(neigh_costs.mean().item())
                    before_check = best_cost
                    if neighborhood > slot0_best_cost:
                        best_action = slot0_best_action
                        best_cost = slot0_best_cost
                        stop_reason = f"hybrid_v3_smooth_slot0_C{cem_iters_run}"
                    if trace is not None:
                        trace.update(noise=noise, z=z_init_det, primary=best_action, neighborhood=neighborhood)

            # Default gate is the V3.1 ratio. The fitted control uses only
            # scores already available from the completed first pass.
            restart_ratio = float(cfg.get("restart_plateau_ratio", 0.0))
            if median_restart:
                # Require the best-to-refined gain to match the first pool's
                # median-to-best gain on a log scale. Costs here are nonnegative.
                restart_ratio = iter0_min_cost / initial_median if initial_median > 0 else 0.
            pre_restart_cost = best_cost
            did_restart = False
            restart_improved = False
            # Gate plateau restart on cold replans only (warm-started replans already start at low iter0_min_cost).
            if (not did_fallback) and (not used_warm_start) and restart_ratio > 0.0 and iter0_min_cost is not None and iter0_min_cost > 0.0:
                cost_ratio = best_cost / (iter0_min_cost if median_restart else max(abs(iter0_min_cost), 1e-6))
                if rescue_cfg and cost_ratio > restart_ratio:
                    # Check another motion prior before paying for the wide restart.
                    # Preserve the original stream if a wide restart is still needed.
                    resume_rng = self.local_generator.get_state()
                    self.local_generator.set_state(rescue_rng)
                    self.exp_cfg = rescue_cfg
                    try:
                        self._plan_once(z_init, steps_left)
                        rescue = self.last_plan_meta
                        rescue_action = self._prev_mean
                    finally:
                        self.exp_cfg = cfg
                        self.local_generator.set_state(resume_rng)
                    total_candidates += rescue["total_candidates"]
                    total_pred_steps += rescue["total_pred_steps"]
                    cem_iters_run += rescue["cem_iters"]
                    adam_steps_run += rescue["adam_steps_run"]
                    if rescue["final_min_cost"] < best_cost:
                        best_action = rescue_action
                        best_cost = rescue["final_min_cost"]
                        rescue_improved = True
                        stop_reason = "correlated_proposal"
                    cost_ratio = best_cost / max(abs(iter0_min_cost), 1e-6)
                retry = cost_ratio > restart_ratio
                if gate is not None:
                    gate_values = restart_gate.features(best_cost, iter0_min_cost, cem_best_cost, step0_min_cost,
                                                        before_check, slot0_best_cost, neighborhood)
                    gate_score = restart_gate.score(gate, gate_values)
                    retry = gate_score > gate["threshold"]
                # The probe also observes retries the normal policy would skip.
                # Its output is for replay only and never used as a deployment arm.
                if retry or trace is not None:
                    if trace is not None:
                        trace["retry_start"] = time.perf_counter()
                    did_restart = True
                    r_cem_iters = int(cfg.get("restart_cem_iters", 5))
                    r_adam_steps = int(cfg.get("restart_adam_steps", 10))
                    # Fresh-seed CEM from mean=0, std=var_scale
                    r_mean = torch.zeros(plan_length, self.action_dim, device=device)
                    r_std = torch.ones(plan_length, self.action_dim, device=device) * float(self.var_scale)
                    r_last_samples = None
                    r_last_costs = None
                    rst_ctx = (
                        torch.amp.autocast("cuda", dtype=torch.bfloat16)
                        if bool(cfg.get("restart_fp8_cem", False))
                        else self._autocast_ctx()
                    )
                    with torch.no_grad(), rst_ctx:
                        self._feedback_power = None
                        for r_itr in range(r_cem_iters):
                            if feedback and r_itr:
                                self._update_spectrum(r_c, cem_elites)
                            r_acts = r_mean.unsqueeze(1) + r_std.unsqueeze(1) * self._cem_noise(
                                plan_length, cem_samples, device
                            )
                            r_acts[:, 0, :] = r_mean
                            self._clip_max_norms_(r_acts)
                            r_c = self._eval_costs(z_init, r_acts, fp32_obj=cem_fp32_obj, for_restart_cem=True)
                            total_candidates += cem_samples
                            total_pred_steps += cem_samples * plan_length
                            r_el_idx = torch.topk(-r_c, k=min(cem_elites, cem_samples)).indices
                            r_el = r_acts[:, r_el_idx]
                            r_new_mean = r_el.mean(dim=1)
                            r_new_std = r_el.std(dim=1)
                            m_mean = float(getattr(self, "momentum_mean", 0.0) or 0.0)
                            m_std = float(getattr(self, "momentum_std", 0.0) or 0.0)
                            r_mean = (1.0 - m_mean) * r_new_mean + m_mean * r_mean if (r_itr > 0 and m_mean > 0.0) else r_new_mean
                            r_std = (1.0 - m_std) * r_new_std + m_std * r_std if (r_itr > 0 and m_std > 0.0) else r_new_std
                            r_last_samples = r_acts
                            r_last_costs = r_c
                            cem_iters_run += 1

                    # Fresh Phase 2 Adam (exact same compiled batch size adam_k!)
                    r_init, r_lr_vec = self._build_adam_starts_and_lrs(
                        mean=r_mean, std=r_std, last_samples=r_last_samples, last_costs=r_last_costs,
                        best_action=None, plan_length=plan_length, adam_k=adam_k, cfg=cfg, device=device,
                    )
                    r_opt = r_init.detach().float().clone().requires_grad_(True)
                    r_m = torch.zeros_like(r_opt)
                    r_v = torch.zeros_like(r_opt)
                    r_best_cost = float("inf")
                    r_best_act = None
                    r_s0_cost = float("inf")
                    r_s0_act = None
                    for r_step in range(r_adam_steps + 1):
                        r_need_grad = r_step < r_adam_steps
                        with (torch.enable_grad() if r_need_grad else torch.no_grad()):
                            with self._autocast_ctx():
                                r_zp = self._run_unroll(z_init_det, r_opt)
                            with torch.amp.autocast("cuda", enabled=False):
                                r_costs = self.objective(_to_fp32_enc(r_zp), r_opt, keepdims=False).float()
                            total_candidates += adam_k
                            total_pred_steps += adam_k * plan_length
                            r_cd = r_costs.detach()
                            r_min_i = int(r_cd.argmin().item())
                            r_min_c = float(r_cd[r_min_i].item())
                            if r_min_c < r_best_cost:
                                r_best_cost = r_min_c
                                r_best_act = r_opt[:, r_min_i].detach().float().clone()
                            for ms in mean_slots:
                                mc = float(r_cd[ms].item())
                                if mc < r_s0_cost:
                                    r_s0_cost = mc
                                    r_s0_act = r_opt[:, ms].detach().float().clone()
                            if not r_need_grad:
                                break
                            if r_opt.grad is not None:
                                r_opt.grad = None
                            loss = r_costs.sum()
                            (loss if loss_scale == 1 else loss * loss_scale).backward()
                            adam_steps_run += 1
                            with torch.no_grad():
                                g = r_opt.grad
                                if loss_scale != 1:
                                    g.div_(loss_scale)
                                if adam_grad_clip > 0.0:
                                    gn = g.norm(dim=(0, 2), keepdim=True).clamp(min=1e-8)
                                    g = g * (adam_grad_clip / gn).clamp(max=1.0)
                                t_idx = r_step + 1
                                r_m.mul_(adam_beta1).add_(g, alpha=1.0 - adam_beta1)
                                r_v.mul_(adam_beta2).addcmul_(g, g, value=1.0 - adam_beta2)
                                m_hat = r_m / (1.0 - adam_beta1 ** t_idx)
                                v_hat = r_v / (1.0 - adam_beta2 ** t_idx)
                                frac = r_step / max(r_adam_steps - 1, 1)
                                cos_mult = adam_lr_min_ratio + 0.5 * (1.0 - adam_lr_min_ratio) * (1.0 + math.cos(math.pi * frac))
                                r_opt.sub_((r_lr_vec * cos_mult) * m_hat / (v_hat.sqrt() + adam_eps))
                                self._clip_max_norms_(r_opt)

                    # Smoothness check on restart result (using configured smooth_check_k)
                    if smooth_sigma > 0.0 and r_best_act is not None and r_s0_act is not None:
                        r_smooth_k = int(cfg.get("smooth_check_k", adam_k))
                        with torch.no_grad():
                            noise = torch.randn(
                                plan_length, r_smooth_k, self.action_dim, device=device, generator=self.local_generator
                            ) * smooth_sigma
                            rn_acts = r_best_act.unsqueeze(1) + noise
                            self._clip_max_norms_(rn_acts)
                            with self._autocast_ctx():
                                r_zn = self._run_unroll(z_init_det, rn_acts, for_cem=False)
                            with torch.amp.autocast("cuda", enabled=False):
                                rn_costs = self.objective(_to_fp32_enc(r_zn), rn_acts.float(), keepdims=False).float()
                            total_candidates += r_smooth_k
                            total_pred_steps += r_smooth_k * plan_length
                            if float(rn_costs.mean().item()) > r_s0_cost:
                                r_best_act = r_s0_act
                                r_best_cost = r_s0_cost

                    if trace is not None:
                        trace.update(retry_end=time.perf_counter(), retry=r_best_act, retry_cost=r_best_cost)
                    if r_best_act is not None and r_best_cost < best_cost:
                        best_action = r_best_act
                        best_cost = r_best_cost
                        restart_improved = True
                        stop_reason = f"hybrid_v31_restart_win_C{cem_iters_run}"
                    else:
                        stop_reason = f"hybrid_v31_restart_kept1_C{cem_iters_run}"

        adam_time_s = time.perf_counter() - t_adam0

        chosen = best_action if best_action is not None else mean
        self._prev_mean = chosen.detach().float()
        self._has_warm_state = True
        a = chosen[: self.num_act_stepped].float()

        self.last_plan_meta = {
            "iters_run": cem_iters_run + adam_steps_run,
            "cem_iters": cem_iters_run,
            "feedback_updates": self._feedback_count,
            "cem_action_repeat": int(cfg.get("cem_action_repeat", 1)),
            "cem_correlated_block": int(cfg.get("cem_correlated_block", 1)),
            "cem_elites": cem_elites,
            "elite_handoff": elite_handoff,
            "adam_steps_run": adam_steps_run,
            "adam_k": adam_k,
            "cem_time_s": cem_time_s,
            "adam_time_s": adam_time_s,
            "max_iters": cem_iters_max + adam_steps,
            "total_candidates": total_candidates,
            "total_pred_steps": total_pred_steps,
            "stop_reason": stop_reason,
            "cem_best_cost": cem_best_cost,
            "iter0_min_cost": iter0_min_cost,
            "used_warm_start": bool(used_warm_start),
            "did_restart": bool(locals().get("did_restart", False)),
            "restart_improved": bool(locals().get("restart_improved", False)),
            "final_elite_mean": elite_means[-1] if elite_means else None,
            "final_min_cost": best_cost,
            "final_std_mean": cem_std_mean,
        }
        if rescue_cfg:
            self.last_plan_meta.update(
                tried_correlated=rescue is not None, correlated_improved=rescue_improved,
                correlated_cem_iters=rescue["cem_iters"] if rescue else 0,
                correlated_cost=rescue["final_min_cost"] if rescue else None,
                correlated_first_min=rescue["iter0_min_cost"] if rescue else None,
            )
        if "cem_spectral_frames" in cfg:
            self.last_plan_meta["spectral_steps"] = plan_length * cfg["cem_spectral_frames"]
        if reuse_fraction:
            self.last_plan_meta["cached_candidates"] = cached_candidates
        if adam_steps > 0 and adam_k > 0:
            self.last_plan_meta["pre_restart_cost"] = pre_restart_cost
            if midpoint_ratio is not None:
                self.last_plan_meta["midpoint_ratio"] = midpoint_ratio
            if gate_values is not None:
                self.last_plan_meta.update(gate_score=gate_score, gate_inputs=gate_values,
                                           adam_initial_cost=step0_min_cost, before_check=before_check,
                                           center_cost=slot0_best_cost, neighborhood=neighborhood)
            if remaining_refine:
                self.last_plan_meta.update(adam_last_gain=last_gain)
            if median_restart:
                self.last_plan_meta.update(initial_median=initial_median, restart_target=restart_ratio)
        if cfg.get("record_gradient") and adam_steps_run:
            self.last_plan_meta.update(first_grad_norm=float(first_grad.norm()),
                                       first_grad_zero_frac=float((first_grad == 0).float().mean()),
                                       adam_initial_cost=step0_min_cost)
        return PlanningResult(
            actions=a,
            losses=torch.tensor(losses).detach().unsqueeze(-1),
            prev_elite_losses_mean=torch.tensor(elite_means).unsqueeze(-1),
            prev_elite_losses_std=torch.tensor(elite_stds).unsqueeze(-1),
            pred_frames_over_iterations=[],
            predicted_best_encs_over_iterations=[],
        )


HYBRID_PRESETS: Dict[str, Dict[str, Any]] = {
    "fast_a_es_std030": {
        "preset": "a_es_std030",
        "dtype": "bf16",
        "use_sdpa": True,
        "fast_pred": True,
        "compile_mode": "default",
    },
    # Sprint 1B presets (kept for reproducibility)
    "hybrid_C3_K16_S10": {
        "planner_type": "hybrid", "dtype": "bf16", "use_sdpa": True, "fast_pred": True, "compile_mode": "default",
        "cem_iters": 3, "adam_k": 16, "adam_steps": 10, "adam_lr": 0.08, "adam_lr_min_ratio": 0.1, "adam_grad_clip": 5.0,
    },
    "hybrid_C4_K16_S12": {
        "planner_type": "hybrid", "dtype": "bf16", "use_sdpa": True, "fast_pred": True, "compile_mode": "default",
        "cem_iters": 4, "adam_k": 16, "adam_steps": 12, "adam_lr": 0.08, "adam_lr_min_ratio": 0.1, "adam_grad_clip": 5.0,
    },
    "hybrid_C4_K8_S12": {
        "planner_type": "hybrid", "dtype": "bf16", "use_sdpa": True, "fast_pred": True, "compile_mode": "default",
        "cem_iters": 4, "adam_k": 8, "adam_steps": 12, "adam_lr": 0.08, "adam_lr_min_ratio": 0.1, "adam_grad_clip": 5.0,
    },
    "hybrid_C5_K16_S10": {
        "planner_type": "hybrid", "dtype": "bf16", "use_sdpa": True, "fast_pred": True, "compile_mode": "default",
        "cem_iters": 5, "adam_k": 16, "adam_steps": 10, "adam_lr": 0.08, "adam_lr_min_ratio": 0.1, "adam_grad_clip": 5.0,
    },
    # Sprint 1C presets (fixed LR + dual-LR diversity + Adam early stop + calibrated adaptC4_6)
    "hybrid_C4_K16_S14_lr04": {
        "planner_type": "hybrid", "dtype": "bf16", "use_sdpa": True, "fast_pred": True, "compile_mode": "default",
        "cem_iters": 4, "adam_k": 16, "adam_steps": 14, "adam_init_mode": "standard",
        "adam_lr": 0.04, "adam_lr_min_ratio": 0.1, "adam_grad_clip": 5.0,
        "adam_early_stop": True, "adam_min_steps": 6, "adam_rel_tol": 0.005, "adam_patience": 2,
    },
    "hybrid_C4_K16_S14_dualLR": {
        "planner_type": "hybrid", "dtype": "bf16", "use_sdpa": True, "fast_pred": True, "compile_mode": "default",
        "cem_iters": 4, "adam_k": 16, "adam_steps": 14, "adam_init_mode": "dual_lr",
        "dual_lr_low": 0.025, "dual_lr_mid": 0.04, "dual_lr_high": 0.05,
        "adam_lr_min_ratio": 0.1, "adam_grad_clip": 5.0,
        "adam_early_stop": True, "adam_min_steps": 6, "adam_rel_tol": 0.005, "adam_patience": 2,
    },
    "hybrid_C5_K16_S14_dualLR": {
        "planner_type": "hybrid", "dtype": "bf16", "use_sdpa": True, "fast_pred": True, "compile_mode": "default",
        "cem_iters": 5, "adam_k": 16, "adam_steps": 14, "adam_init_mode": "dual_lr",
        "dual_lr_low": 0.025, "dual_lr_mid": 0.04, "dual_lr_high": 0.05,
        "adam_lr_min_ratio": 0.1, "adam_grad_clip": 5.0,
        "adam_early_stop": True, "adam_min_steps": 6, "adam_rel_tol": 0.005, "adam_patience": 2,
    },
    "hybrid_adaptC4_6_K16_S14_dualLR": {
        "planner_type": "hybrid", "dtype": "bf16", "use_sdpa": True, "fast_pred": True, "compile_mode": "default",
        "cem_iters_min": 4, "cem_iters_max": 6, "handoff_std": 0.74, "handoff_rel_imp": 0.15,
        "adam_k": 16, "adam_steps": 14, "adam_init_mode": "dual_lr",
        "dual_lr_low": 0.025, "dual_lr_mid": 0.04, "dual_lr_high": 0.05,
        "adam_lr_min_ratio": 0.1, "adam_grad_clip": 5.0,
        "adam_early_stop": True, "adam_min_steps": 6, "adam_rel_tol": 0.005, "adam_patience": 2,
    },
    # Sprint 2 Finalists (SM120 FP8 CEM + exact BF16 Adam with widened triLR [0.025/0.045/0.08], fixed S=14)
    "fp8_a_es_std030": {
        "preset": "a_es_std030",
        "dtype": "bf16",
        "use_sdpa": True,
        "fast_pred": True,
        "fp8_cem": True,
        "compile_mode": "default",
    },
    "bf16_hybrid_C5_triLR": {
        "planner_type": "hybrid", "dtype": "bf16", "use_sdpa": True,
        "fast_pred": True, "fp8_cem": False, "compile_mode": "default",
        "cem_iters": 5, "adam_k": 16, "adam_steps": 14, "adam_init_mode": "dual_lr",
        "dual_lr_low": 0.025, "dual_lr_mid": 0.045, "dual_lr_high": 0.08,
        "adam_lr_min_ratio": 0.1, "adam_grad_clip": 5.0, "adam_early_stop": False,
    },
    "fp8_hybrid_C5_triLR": {
        "planner_type": "hybrid", "dtype": "bf16", "use_sdpa": True,
        "fast_pred": True, "fp8_cem": True, "compile_mode": "default",
        "cem_iters": 5, "adam_k": 16, "adam_steps": 14, "adam_init_mode": "dual_lr",
        "dual_lr_low": 0.025, "dual_lr_mid": 0.045, "dual_lr_high": 0.08,
        "adam_lr_min_ratio": 0.1, "adam_grad_clip": 5.0, "adam_early_stop": False,
    },
    "fp8_hybrid_C6_triLR": {
        "planner_type": "hybrid", "dtype": "bf16", "use_sdpa": True,
        "fast_pred": True, "fp8_cem": True, "compile_mode": "default",
        "cem_iters": 6, "adam_k": 16, "adam_steps": 14, "adam_init_mode": "dual_lr",
        "dual_lr_low": 0.025, "dual_lr_mid": 0.045, "dual_lr_high": 0.08,
        "adam_lr_min_ratio": 0.1, "adam_grad_clip": 5.0, "adam_early_stop": False,
    },
    # Sprint 3A: Exact 0-Diff BF16 Basin-Verified Hybrid (zero FP8 basin-hopping!)
    "bf16_v2_std058_K12_S10": {
        "planner_type": "hybrid", "dtype": "bf16", "use_sdpa": True,
        "fast_pred": True, "fp8_cem": False, "compile_mode": "default", "fp32_objective": False,
        "cem_iters_min": 5, "cem_iters_max": 14, "handoff_std": 0.58, "handoff_rel_imp": 0.12,
        "adam_k": 12, "adam_steps": 10, "adam_init_mode": "tri_lr",
        "dual_lr_low": 0.020, "dual_lr_mid": 0.040, "dual_lr_high": 0.065,
        "adam_lr_min_ratio": 0.1, "adam_grad_clip": 5.0, "adam_early_stop": False,
    },
    "bf16_v2_std055_K12_S10": {
        "planner_type": "hybrid", "dtype": "bf16", "use_sdpa": True,
        "fast_pred": True, "fp8_cem": False, "compile_mode": "default", "fp32_objective": False,
        "cem_iters_min": 5, "cem_iters_max": 14, "handoff_std": 0.55, "handoff_rel_imp": 0.12,
        "adam_k": 12, "adam_steps": 10, "adam_init_mode": "tri_lr",
        "dual_lr_low": 0.020, "dual_lr_mid": 0.040, "dual_lr_high": 0.065,
        "adam_lr_min_ratio": 0.1, "adam_grad_clip": 5.0, "adam_early_stop": False,
    },
    "bf16_v2_std055_K8_S10": {
        "planner_type": "hybrid", "dtype": "bf16", "use_sdpa": True,
        "fast_pred": True, "fp8_cem": False, "compile_mode": "default", "fp32_objective": False,
        "cem_iters_min": 5, "cem_iters_max": 14, "handoff_std": 0.55, "handoff_rel_imp": 0.12,
        "adam_k": 8, "adam_steps": 10, "adam_init_mode": "tri_lr",
        "dual_lr_low": 0.020, "dual_lr_mid": 0.040, "dual_lr_high": 0.065,
        "adam_lr_min_ratio": 0.1, "adam_grad_clip": 5.0, "adam_early_stop": False,
    },
    "bf16_v2_std050_K8_S10": {
        "planner_type": "hybrid", "dtype": "bf16", "use_sdpa": True,
        "fast_pred": True, "fp8_cem": False, "compile_mode": "default", "fp32_objective": False,
        "cem_iters_min": 5, "cem_iters_max": 14, "handoff_std": 0.50, "handoff_rel_imp": 0.12,
        "adam_k": 8, "adam_steps": 10, "adam_init_mode": "tri_lr",
        "dual_lr_low": 0.020, "dual_lr_mid": 0.040, "dual_lr_high": 0.065,
        "adam_lr_min_ratio": 0.1, "adam_grad_clip": 5.0, "adam_early_stop": False,
    },
    # Sprint 3C: Pure Exact-BF16 Post-Lock Shrink CEM (Cand A1/A2) + Safe Hybrid V3 (Cand B)
    "fast_bl_std060_n96_std030": {
        "preset": "a_es_std030",
        "dtype": "bf16",
        "use_sdpa": True,
        "fast_pred": True,
        "compile_mode": "default",
        "sample_mode": "std_gate_two_stage",
        "decay_start_iter": 6,
        "shrink_std": 0.60,
        "min_samples": 96,
    },
    "fast_bl_std055_n96_std030": {
        "preset": "a_es_std030",
        "dtype": "bf16",
        "use_sdpa": True,
        "fast_pred": True,
        "compile_mode": "default",
        "sample_mode": "std_gate_two_stage",
        "decay_start_iter": 6,
        "shrink_std": 0.55,
        "min_samples": 96,
    },
    "bf16_v3_std055_K8_S10_safe": {
        "planner_type": "hybrid", "dtype": "bf16", "use_sdpa": True,
        "fast_pred": True, "fp8_cem": False, "compile_mode": "default", "fp32_objective": False,
        "cem_iters_min": 5, "cem_iters_max": 14, "handoff_std": 0.55, "handoff_rel_imp": 0.12,
        "adam_k": 8, "adam_steps": 10, "adam_init_mode": "tri_lr", "carry_early_best": False,
        "dual_lr_low": 0.020, "dual_lr_mid": 0.040, "dual_lr_high": 0.065,
        "adam_lr_min_ratio": 0.1, "adam_grad_clip": 5.0, "adam_early_stop": False,
        "adam_fallback_rel_drop": 0.08, "fallback_cem_n": 96, "fallback_std_tol": 0.30,
        "fallback_patience": 2, "fallback_max_cem_iters": 30,
        "smooth_check_sigma": 0.04, "smooth_check_k": 8,
    },
    # Sprint 4A: V3.1 Dimensionless Plateau-Escape Restart + Smoothness Filter (BF16 & 10-bit FP16!)
    "bf16_v31_K8_S10_restart": {
        "planner_type": "hybrid", "dtype": "bf16", "use_sdpa": True,
        "fast_pred": True, "fp8_cem": False, "compile_mode": "default", "fp32_objective": False,
        "cem_iters_min": 5, "cem_iters_max": 14, "handoff_std": 0.55, "handoff_rel_imp": 0.12,
        "adam_k": 8, "adam_steps": 10, "adam_init_mode": "tri_lr", "carry_early_best": False,
        "dual_lr_low": 0.020, "dual_lr_mid": 0.045, "dual_lr_high": 0.075,
        "adam_lr_min_ratio": 0.1, "adam_grad_clip": 5.0, "adam_early_stop": False,
        "smooth_check_sigma": 0.04, "smooth_check_k": 8,
        "restart_plateau_ratio": 0.45, "restart_cem_iters": 5, "restart_adam_steps": 10,
    },
    "bf16_v31_K12_S12_restart": {
        "planner_type": "hybrid", "dtype": "bf16", "use_sdpa": True,
        "fast_pred": True, "fp8_cem": False, "compile_mode": "default", "fp32_objective": False,
        "cem_iters_min": 5, "cem_iters_max": 14, "handoff_std": 0.55, "handoff_rel_imp": 0.12,
        "adam_k": 12, "adam_steps": 12, "adam_init_mode": "tri_lr", "carry_early_best": False,
        "dual_lr_low": 0.020, "dual_lr_mid": 0.045, "dual_lr_high": 0.075,
        "adam_lr_min_ratio": 0.1, "adam_grad_clip": 5.0, "adam_early_stop": False,
        "smooth_check_sigma": 0.04, "smooth_check_k": 12,
        "restart_plateau_ratio": 0.45, "restart_cem_iters": 5, "restart_adam_steps": 10,
    },
    "fp16_v31_K8_S10_restart": {
        "planner_type": "hybrid", "dtype": "fp16", "use_sdpa": True,
        "fast_pred": True, "fp8_cem": False, "compile_mode": "default", "fp32_objective": False,
        "cem_iters_min": 5, "cem_iters_max": 14, "handoff_std": 0.55, "handoff_rel_imp": 0.12,
        "adam_k": 8, "adam_steps": 10, "adam_init_mode": "tri_lr", "carry_early_best": False,
        "dual_lr_low": 0.020, "dual_lr_mid": 0.045, "dual_lr_high": 0.075,
        "adam_lr_min_ratio": 0.1, "adam_grad_clip": 5.0, "adam_early_stop": False,
        "smooth_check_sigma": 0.04, "smooth_check_k": 8,
        "restart_plateau_ratio": 0.45, "restart_cem_iters": 5, "restart_adam_steps": 10,
    },
    # Sprint 5A: Push DINO-WM strictly past 5.5x-6.5x (zero primary-pass FP8 risk!)
    "fp16_v32_fp8rst": {
        "planner_type": "hybrid", "dtype": "fp16", "use_sdpa": True,
        "fast_pred": True, "fp8_cem": False, "restart_fp8_cem": True, "compile_mode": "default", "fp32_objective": False,
        "cem_iters_min": 5, "cem_iters_max": 14, "handoff_std": 0.55, "handoff_rel_imp": 0.12,
        "adam_k": 8, "adam_steps": 10, "adam_init_mode": "tri_lr", "carry_early_best": False,
        "dual_lr_low": 0.020, "dual_lr_mid": 0.045, "dual_lr_high": 0.075,
        "adam_lr_min_ratio": 0.1, "adam_grad_clip": 5.0, "adam_early_stop": False,
        "smooth_check_sigma": 0.04, "smooth_check_k": 8,
        "restart_plateau_ratio": 0.45, "restart_cem_iters": 5, "restart_adam_steps": 10,
    },
    "fp16_v32_std058_fp8rst": {
        "planner_type": "hybrid", "dtype": "fp16", "use_sdpa": True,
        "fast_pred": True, "fp8_cem": False, "restart_fp8_cem": True, "compile_mode": "default", "fp32_objective": False,
        "cem_iters_min": 5, "cem_iters_max": 14, "handoff_std": 0.58, "handoff_rel_imp": 0.12,
        "adam_k": 8, "adam_steps": 10, "adam_init_mode": "tri_lr", "carry_early_best": False,
        "dual_lr_low": 0.020, "dual_lr_mid": 0.045, "dual_lr_high": 0.075,
        "adam_lr_min_ratio": 0.1, "adam_grad_clip": 5.0, "adam_early_stop": False,
        "smooth_check_sigma": 0.04, "smooth_check_k": 8,
        "restart_plateau_ratio": 0.45, "restart_cem_iters": 5, "restart_adam_steps": 10,
    },
    "fp16_v32_post6_n160_fp8rst": {
        "planner_type": "hybrid", "dtype": "fp16", "use_sdpa": True,
        "fast_pred": True, "fp8_cem": False, "restart_fp8_cem": True, "compile_mode": "default", "fp32_objective": False,
        "cem_iters_min": 5, "cem_iters_max": 14, "handoff_std": 0.55, "handoff_rel_imp": 0.12,
        "cem_post_iter_start": 6, "cem_post_iter_samples": 160,
        "adam_k": 8, "adam_steps": 10, "adam_init_mode": "tri_lr", "carry_early_best": False,
        "dual_lr_low": 0.020, "dual_lr_mid": 0.045, "dual_lr_high": 0.075,
        "adam_lr_min_ratio": 0.1, "adam_grad_clip": 5.0, "adam_early_stop": False,
        "smooth_check_sigma": 0.04, "smooth_check_k": 8,
        "restart_plateau_ratio": 0.45, "restart_cem_iters": 5, "restart_adam_steps": 10,
    },
}
