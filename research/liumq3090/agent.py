"""Run liumq search inside the local evaluator, preserving its episode and RNG streams."""
import json
import math
from pathlib import Path
from time import perf_counter

import torch

from evals.simu_env_planning.planning.gc_agent import GC_Agent
from experiments.paired_eval import get_default_sdpa, install_planner


class LocalAgent(GC_Agent):
    def __init__(self, cfg, model, **kwargs):
        super().__init__(cfg, model, **kwargs)
        self.spec = dict(cfg.liumq)
        if self.spec["dtype"] != "fp32" or self.spec["fp8_cem"] or self.spec["restart_fp8_cem"]:
            raise ValueError("Expected FP32 search")
        torch.set_float32_matmul_precision("highest")
        torch.backends.cudnn.allow_tf32 = False
        model.float()
        model.model.float()
        self.guide = self.spec.get("damp_reach", False)
        if self.guide:
            from experiments.paired_eval_mw import damp_reach_actions
            self.damp = damp_reach_actions
            if cfg.task_specification.task not in ("mw-reach", "mw-reach-wall") or cfg.action_dim != 4:
                raise ValueError("Expected a four-dimensional Reach task")
        if cfg.action_ratio != self.spec["cem_spectral_frames"] or model.action_dim != cfg.action_dim * cfg.action_ratio:
            raise ValueError("Unexpected primitive action layout")
        install_planner(cfg, self, model, self.spec, get_default_sdpa(model))
        self.warmed = False

    def record(self, **values):
        with (Path(self.cfg.work_dir) / f"planning-{self.cfg.rank}.jsonl").open("a") as out:
            print(json.dumps(values, allow_nan=False), file=out)

    @torch.no_grad()
    def set_goal(self, goal_state):
        self.planner.reset_episode_state()
        self.initial_distance = None
        if self.guide:
            self.goal_hand = goal_state["proprio"]
        super().set_goal(goal_state)

    def _search(self, obs, steps_left):
        with torch.no_grad(), torch.amp.autocast("cuda", enabled=False):
            return super().act(obs, steps_left=steps_left)

    def act(self, obs, steps_left=None):
        if not self.warmed:
            state = self.local_gpu_generator.get_state()
            warm = self._search(obs, steps_left)
            weights = {p.dtype for p in self.model.model.parameters() if p.is_floating_point()}
            if weights != {torch.float32} or warm.dtype != torch.float32:
                raise RuntimeError(f"Unexpected precision: {weights}, {warm.dtype}")
            self.record(dtype="fp32", matmul=torch.get_float32_matmul_precision(),
                        cudnn_tf32=torch.backends.cudnn.allow_tf32, action_dtype=str(warm.dtype))
            self.local_gpu_generator.set_state(state)
            self.planner.reset_episode_state()
            self.warmed = True
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
        start = perf_counter()
        action = self._search(obs, steps_left)
        if self.guide:
            action, distance, _ = self.damp(action, obs["proprio"], self.goal_hand, self.initial_distance,
                                            self.preprocessor, goal_feedback=self.spec["goal_feedback"])
            if self.initial_distance is None:
                self.initial_distance = distance
        torch.cuda.synchronize()
        elapsed = perf_counter() - start
        meta = self.planner.last_plan_meta
        if not torch.isfinite(action).all() or not math.isfinite(meta["final_min_cost"]):
            raise ValueError("Nonfinite search result")
        self.record(used_warm_start=meta["used_warm_start"], var_scale=float(self.planner.var_scale),
                    plan_s=elapsed, peak_bytes=torch.cuda.max_memory_allocated(), guide=self.guide,
                    **{k: meta[k] for k in ("total_candidates", "total_pred_steps", "cem_iters",
                                            "adam_steps_run", "did_restart", "final_min_cost")})
        return action
