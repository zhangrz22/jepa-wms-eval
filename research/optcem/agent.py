"""Native full-budget CEM with the same accelerated predictor as the paired pilot."""
import json
from functools import partial
from pathlib import Path
from time import perf_counter

import torch

from evals.simu_env_planning.planning.gc_agent import GC_Agent, damp_reach_actions
from research.cem_interventions.policies import temporal_noise


def spectral_noise(raw):
    """Apply the hybrid planner's spectrum over physical time, never across candidates."""
    horizon, count, width = raw.shape
    if width % 5:
        raise ValueError("Expected five physical actions per model step")
    physical = raw.transpose(0, 1).reshape(count, horizon * 5, -1)
    return temporal_noise(physical).reshape(count, horizon, width).transpose(0, 1)


class LocalAgent(GC_Agent):
    def __init__(self, cfg, model, **kwargs):
        super().__init__(cfg, model, **kwargs)
        p = self.planner
        bounds = None
        if cfg.optcem.get("project") and not cfg.task_specification.task.startswith("pusht"):
            limits = self.preprocessor.normalize_actions(torch.tensor([[-1.], [1.]]))
            bounds = tuple(v.repeat(cfg.action_ratio).to(self.device) for v in limits)
        p.action_bounds = bounds
        self.gradcem = cfg.optcem.get("gradcem")
        self.arm = cfg.optcem.get("arm")
        if self.arm == "fixed-hybrid":
            from experiments.paired_eval import get_default_sdpa, install_planner
            torch.set_float32_matmul_precision("highest")
            torch.backends.cudnn.allow_tf32 = False
            model.float().eval()
            model.model.float()
            install_planner(cfg, self, model, dict(cfg.optcem.hybrid), get_default_sdpa(model))
            self.planner.action_bounds = bounds
            self.warmed = set()
            return
        if self.arm == "cem-gd":
            from research.optcem.cem_gd import plan
            model.requires_grad_(False)
            model.model.requires_grad_(False)
            p.cemgd_previous = None
            p.plan = partial(plan, p)
        elif self.arm == "spectral-short":
            if (p.iterations, p.num_samples, p.num_elites) not in ((5,300,10),(5,150,5)):
                raise ValueError("Unexpected short search budget")
        elif self.gradcem:
            from research.optcem.gradcem import plan
            model.requires_grad_(False)
            model.model.requires_grad_(False)
            if cfg.meta.quick_debug:
                p.iterations, p.num_samples, p.num_elites = 10, 100, 20
            if (p.iterations, p.num_samples, p.num_elites, p.horizon) != (10, 100, 20, 6):
                raise ValueError("Unexpected GradCEM budget")
            p.plan = partial(plan, p, **dict(self.gradcem))
        elif not cfg.meta.quick_debug:
            rounds = 15 if cfg.task_specification.task.startswith("mw-") else 30
            if (p.iterations, p.num_samples, p.num_elites, p.horizon) != (rounds, 300, 10, 6):
                raise ValueError("Unexpected CEM budget")
        torch.set_float32_matmul_precision("highest")
        torch.backends.cudnn.allow_tf32 = False
        model.float().eval()
        if self.arm == "original-cem":
            self.mppi = self.spectral = False
            if cfg.planner.planner_name != "cem" or p.decode_each_iteration or p.distribute_planner:
                raise ValueError("Expected native single-rank CEM without video decoding")
            self.warmed = set()
            return
        from experiments.paired_eval import _get_fast_unroll_for_model
        self.fast = _get_fast_unroll_for_model(model, dict(cfg.optcem))
        self.native = p.unroll
        self.mppi = cfg.planner.planner_name == "mppi"
        if self.mppi:
            # Keep weighted final elite selection, disable post-selection exploration.
            p.plan = partial(p.plan, eval_mode=True)
        self.spectral = "spectral_frames" in cfg.optcem
        if self.spectral:
            if cfg.optcem.spectral_frames != 5 or cfg.action_ratio != 5 or p.action_dim % 5:
                raise ValueError("Spectral ablation requires five distinct physical actions per model step")
            p.noise_transform = spectral_noise
        p.omit_diagnostics = True
        p.unroll = self.fast_final
        self.warmed = set()

    def set_goal(self, goal_state):
        import os
        self.hand_feedback = self.cfg.optcem.get("guidance", os.getenv("JEPA_REACH_GUIDE") == "1")
        if self.hand_feedback:
            assert self.cfg.task_specification.task == "mw-reach-wall"
            self.hand_target = goal_state["proprio"]
            self.initial_distance = None
        if self.arm == "fixed-hybrid":
            self.planner.reset_episode_state()
        if self.arm == "cem-gd":
            self.planner.cemgd_previous = None
        super().set_goal(goal_state)

    def fast_final(self, z, actions):
        return self.fast.unroll(z, act_suffix=actions, return_final_only=True)

    def record(self, **values):
        with (Path(self.cfg.work_dir) / f"planning-{self.cfg.rank}.jsonl").open("a") as out:
            print(json.dumps(values, allow_nan=False), file=out)

    def warm(self, obs, horizon):
        if self.objective.sum_all_diffs:
            raise ValueError("Final-only optimization requires a terminal objective")
        p = self.planner
        z = self.model.encode(obs.to(self.device).unsqueeze(0), act=True)
        gen = self.local_gpu_generator.clone_state()
        width = 300 if self.arm == "cem-gd" else p.num_samples
        raw = torch.randn(horizon, width, p.action_dim, device=p.device, generator=gen)
        if self.gradcem:
            from research.optcem.gradcem import evaluate
            ref = self.objective(self.native(z, raw), raw, keepdims=False).flatten()
            opt, grad = evaluate(p, z, raw, self.gradcem.chunk)
            overlap = len(set(ref.topk(20, largest=False).indices.tolist()) &
                          set(opt.topk(20, largest=False).indices.tolist()))
            self.record(sampler="gradcem", horizon=horizon, precision=torch.get_float32_matmul_precision(),
                        max_cost_error=float((opt-ref).abs().max()), elite_overlap=overlap,
                        gradient_norm=float(grad.norm()), candidates=p.num_samples*p.iterations)
            if not torch.allclose(opt, ref, rtol=1e-3, atol=1e-5) or overlap < 19 or not float(grad.norm()) > 0:
                raise RuntimeError("GradCEM warmup mismatch")
            self.warmed.add(horizon)
            return
        if self.arm == "cem-gd":
            from research.optcem.gradcem import evaluate
            ref = self.objective(self.native(z, raw), raw, keepdims=False).flatten()
            opt = self.objective(p.unroll(z, raw), raw, keepdims=False).flatten()
            _, grad = evaluate(p, z, raw[:, :1], 1)
            small = raw[:, :10].contiguous()
            check = self.objective(p.unroll(z, small), small, keepdims=False).flatten()
            torch.testing.assert_close(opt, ref, rtol=1e-3, atol=1e-5)
            torch.testing.assert_close(check, ref[:10], rtol=1e-3, atol=1e-5)
            if not grad.isfinite().all() or not grad.norm() > 0:
                raise ValueError("Invalid CEM-GD warmup gradient")
            self.record(sampler=self.arm, horizon=horizon, gradient_norm=float(grad.norm()),
                        max_cost_error=float((opt-ref).abs().max()))
            self.warmed.add(horizon)
            return
        if self.mppi:
            a = p.max_std * raw
        else:
            a = p.var_scale * (p.noise_transform(raw) if self.spectral else raw)
            a[:, 0] = 0
        if not self.mppi and p.max_norms is not None:
            for dims, limit in zip(p.max_norm_dims, p.max_norms):
                a[:, :, dims] = a[:, :, dims].clamp(-limit, limit)
        if self.arm == "original-cem":
            # Exercise both native batch sizes without advancing the planner RNG.
            for batch in (a, a[:, :1].contiguous()):
                if not torch.isfinite(p.cost_function(batch, z)).all():
                    raise ValueError("Non-finite native CEM warmup")
            self.record(sampler=self.arm, horizon=horizon, precision=torch.get_float32_matmul_precision(),
                        cudnn_tf32=torch.backends.cudnn.allow_tf32, candidates=p.num_samples * p.iterations)
            self.warmed.add(horizon)
            return
        ref = self.objective(self.native(z, a), a).flatten()
        opt = self.objective(self.fast_final(z, a), a).flatten()
        overlap = len(set(ref.topk(p.num_elites, largest=False).indices.tolist()) &
                      set(opt.topk(p.num_elites, largest=False).indices.tolist()))
        self.record(sampler="mppi-eval" if self.mppi else ("spectral" if self.spectral else "white"), horizon=horizon, max_cost_error=float((ref-opt).abs().max()), elite_overlap=overlap,
                    precision=torch.get_float32_matmul_precision(), candidates=p.num_samples * p.iterations)
        if not torch.allclose(ref, opt, rtol=1e-3, atol=1e-5) or overlap < p.num_elites - 1:
            raise RuntimeError("CEM warmup mismatch")
        self.warmed.add(horizon)

    @torch.no_grad()
    def act(self, obs, steps_left=None):
        h = min(self.planner.horizon, steps_left or self.planner.horizon)
        if h not in self.warmed:
            if self.arm == "fixed-hybrid":
                state = self.local_gpu_generator.get_state()
                warm = super().act(obs, steps_left=steps_left)
                assert warm.dtype == torch.float32 and torch.isfinite(warm).all()
                self.local_gpu_generator.set_state(state)
                self.planner.reset_episode_state()
                self.record(sampler=self.arm, precision=torch.get_float32_matmul_precision(), horizon=h)
                self.warmed.add(h)
            else:
                self.warm(obs, h)
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
        start = perf_counter()
        action = super().act(obs, steps_left=steps_left)
        feedback = {}
        if self.hand_feedback:
            action, distance, gain = damp_reach_actions(
                action, obs["proprio"], self.hand_target, self.initial_distance, self.preprocessor, goal_feedback=True
            )
            if self.initial_distance is None:
                self.initial_distance = distance
            feedback = dict(guide=True, gain=gain, distance=distance)
        torch.cuda.synchronize()
        seconds = perf_counter() - start
        if action.dtype != torch.float32 or not torch.isfinite(action).all():
            raise ValueError("Expected finite FP32 actions")
        details = self.planner.cemgd_stats if self.arm == "cem-gd" else {}
        if self.arm == "fixed-hybrid":
            meta = self.planner.last_plan_meta
            passes = 1 + int(meta["did_restart"])
            assert not meta["elite_handoff"] and meta["cem_iters"] == 5*passes
            assert meta["adam_steps_run"] == 10*passes
            details = {k: meta[k] for k in ("cem_iters", "adam_steps_run", "did_restart", "total_candidates",
                                            "total_pred_steps", "final_min_cost", "restart_improved", "iter0_min_cost")}
        elif self.arm == "spectral-short":
            details = dict(cem_iters=5, adam_steps_run=0, did_restart=False, total_candidates=5*self.planner.num_samples,
                           total_pred_steps=h*5*self.planner.num_samples)
        if self.gradcem:
            trace = self.planner.grad_trace
            details = dict(first_cost=float(trace[0, 0]), last_pre_update_cost=float(trace[-1, 0]),
                           backward_batches=len(trace)*(self.planner.num_samples//self.gradcem.chunk))
        self.record(**feedback, plan_s=seconds, peak_bytes=torch.cuda.max_memory_allocated(), horizon=h, **details)
        return action
