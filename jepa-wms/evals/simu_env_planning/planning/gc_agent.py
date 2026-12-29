# Copyright (c) Facebook, Inc. and its affiliates.
# All rights reserved.
#
# The below code is inspired from TD-MPC2 https://github.com/nicklashansen/tdmpc2
# licensed under the MIT License

import json
import os
import time
from pathlib import Path

import torch

from evals.simu_env_planning.planning.planning.objectives import (
    ReprTargetCosMPCObjective,
    ReprTargetDistL1MPCObjective,
    ReprTargetDistMPCObjective,
)
from evals.simu_env_planning.planning.planning.planner import (
    AdamPlanner,
    CEMPlanner,
    GradientDescentPlanner,
    MPPIPlanner,
    NevergradPlanner,
)
from src.utils.logging import get_logger

logger = get_logger(__name__)


class GC_Agent:
    """A modification of TDMPC2 that
    allows for pre-training offline in self-supervised manner.
    Allows for not using the reward information during pre-training.
    """

    def __init__(self, cfg, model, dset=None, preprocessor=None):
        self.cfg = cfg
        self.device = torch.device("cpu" if str(getattr(cfg, "device", None)) == "cpu" else "cuda:0")
        logger.info("🏗️  Initializing GC_Agent with WorldModel")
        self.model = model
        self.dset = dset
        if hasattr(self.dset, "frames_per_clip") and cfg.task_specification.goal_source == "dset":
            if self.dset.frames_per_clip < cfg.frameskip * cfg.task_specification.goal_H + 1:
                self.dset.frames_per_clip = cfg.frameskip * cfg.task_specification.goal_H + 1
        self.preprocessor = preprocessor
        self.local_generator = torch.Generator(device="cpu")
        self.local_gpu_generator = torch.Generator(device=self.device)
        self.local_generator.manual_seed(cfg.local_seed)
        self.local_gpu_generator.manual_seed(cfg.local_seed)

        self.model.eval()
        self.goal_state = None
        self.demo = cfg.get("demo")
        self.token_eval = cfg.get("token_eval")
        if self.demo and self.token_eval:
            raise ValueError("DemoProp and token selection are separate baselines")
        if (self.demo or self.token_eval) and cfg.planner.planner_name != "cem":
            raise ValueError("DemoProp and token selection require CEM")
        if self.demo in ("restrict", "warm", "warm5", "average"):
            from .demoprop import DemoIndex
            self.index = DemoIndex(self.device, cfg.task_specification.task, dset)
        self._prev_losses = None
        # --------
        if self.cfg.planner.planner_name == "nevergrad":
            self.planner = NevergradPlanner(
                unroll=self.model.unroll,
                action_dim=self.model.action_dim,
                decode_unroll=self.model.decode_unroll,
                **self.cfg.planner,
            )
        elif self.cfg.planner.planner_name == "icem":
            self.planner = self.make_icem_planner()
        elif self.cfg.planner.planner_name == "grasp":
            from .planning.grasp import GRASPPlanner
            self.planner = GRASPPlanner(self.model, self.cfg.planner, self.local_gpu_generator)
        elif self.cfg.planner.planner_name == "cem":
            self.planner = CEMPlanner(
                unroll=self.model.unroll,
                action_dim=self.model.action_dim,
                action_masks=None,
                local_generator=self.local_gpu_generator,
                decode_unroll=self.model.decode_unroll,
                **self.cfg.planner,
            )
        elif self.cfg.planner.planner_name == "mppi":
            self.planner = MPPIPlanner(
                unroll=self.model.unroll,
                action_dim=self.model.action_dim,
                action_masks=None,
                local_generator=self.local_gpu_generator,
                decode_unroll=self.model.decode_unroll,
                **self.cfg.planner,
            )
        elif self.cfg.planner.planner_name == "gd":
            self.planner = GradientDescentPlanner(
                unroll=self.model.unroll,
                action_dim=self.model.action_dim,
                action_masks=None,
                local_generator=self.local_gpu_generator,
                decode_unroll=self.model.decode_unroll,
                **self.cfg.planner,
            )
        elif self.cfg.planner.planner_name == "adam":
            self.planner = AdamPlanner(
                unroll=self.model.unroll,
                action_dim=self.model.action_dim,
                action_masks=None,
                local_generator=self.local_gpu_generator,
                decode_unroll=self.model.decode_unroll,
                **self.cfg.planner,
            )
        else:
            raise ValueError(f"Unknown planner: {self.cfg.planner}")

    def make_icem_planner(self, overrides=None, eval_chunk_size=None):
        from .planning.icem import ICEMPlanner
        pack = int(self.cfg.action_ratio)
        bounds = None
        # Push-T consumes relative displacements despite its absolute-coordinate Box.
        if not self.cfg.task_specification.task.startswith("pusht"):
            limits = torch.tensor([[-1.0], [1.0]])
            bounds = tuple(v.repeat(pack).to(self.device) for v in self.preprocessor.normalize_actions(limits))
        options = dict(self.cfg.planner)
        options.update(overrides or {})
        return ICEMPlanner(
            unroll=self.model.unroll, action_dim=self.model.action_dim, frame_pack=pack,
            local_generator=self.local_gpu_generator, bounds=bounds, eval_chunk_size=eval_chunk_size, **options,
        )

    @torch.no_grad()
    def set_goal(self, goal_state):
        """
        goal_state:
        - rgb : [T, C, H, W] if not cfg.task_specification.obs_concat_channels with T >= tubelet_size_enc
        """
        assert goal_state is not None, "Goal state must be set first for gc agent."
        if self.cfg.planner.planner_name == "icem":
            self.planner.reset()
        self.guide_reach = (
            self.cfg.planner.planner_name == "icem"
            and self.cfg.get("hand_guidance", os.getenv("JEPA_REACH_GUIDE") == "1")
        ) or bool(self.token_eval and self.token_eval.get("hand_guidance"))
        if self.guide_reach:
            if self.cfg.task_specification.task != "mw-reach-wall":
                raise ValueError("Reach guidance requires mw-reach-wall")
            self.hand_target = goal_state["proprio"]
            self.initial_distance = None
        self.goal_state = goal_state.unsqueeze(0)
        # Keep the upstream goal encoding for post-episode diagnostics.
        self.goal_state_enc = self.model.encode(self.goal_state, act=False).detach()
        if self.cfg.planner.planning_objective.objective_type == "L2":
            # Careful: unsqueeze applies to TensorDicts
            self.objective = ReprTargetDistMPCObjective(
                self.cfg, target_enc=self.goal_state_enc, **self.cfg.planner.planning_objective
            )
        elif self.cfg.planner.planning_objective.objective_type == "L1":
            self.objective = ReprTargetDistL1MPCObjective(
                self.cfg, target_enc=self.goal_state_enc, **self.cfg.planner.planning_objective
            )
        elif self.cfg.planner.planning_objective.objective_type == "repr_sim":
            self.objective = ReprTargetCosMPCObjective(
                self.cfg, target_enc=self.goal_state_enc, **self.cfg.planner.planning_objective
            )
        else:
            raise ValueError(f"Unknown objective type: {self.cfg.planner.planning_objective.objective_type}")

        if self.planner is not None:
            self.planner.set_objective(self.objective)

    def plan(
        self,
        z,
        steps_left=None,
    ):
        """
        args:
            z: initial context state
            steps_left: number of steps left in the episode, used to adjust planning horizon.
        Stored variables:
            self.prev_elite_losses_mean: mean loss of the elite action sequence from the previous planning optimizer iteration.
            self.prev_elite_losses_std: std of the loss of the elite action sequence from the previous planning optimizer iteration.
        Returns:
            a: action to take, shape (1, action_dim)
        """
        planning_result = self.planner.plan(
            z,
            steps_left=steps_left,
        )
        self._prev_losses = planning_result.losses
        self._prev_elite_losses_mean = planning_result.prev_elite_losses_mean
        self._prev_elite_losses_std = planning_result.prev_elite_losses_std
        self._prev_pred_frames_over_iterations = planning_result.pred_frames_over_iterations
        self._predicted_best_encs_over_iterations = planning_result.predicted_best_encs_over_iterations
        return planning_result.actions

    def act(
        self,
        obs,
        steps_left=None,
    ):
        """
        Select an action by planning in the latent space of the world model.

        Args:
                obs (torch.Tensor): Observation from the environment.
                t0 (bool): Whether this is the first observation in the episode.
                eval_mode (bool): Whether to use the mean of the action distribution.
                task (int): Task index (only used for multi-task experiments).

        Make sure the models's encode() and unroll() function match: they interact only here:
        unroll() is used in self.plan()

        Returns:
                torch.Tensor: Action to take in the environment.
        """
        raw_obs = obs
        if self.cfg.task_specification.obs == "rgb":
            obs = obs.to(self.device, non_blocking=True).unsqueeze(0)
        elif self.cfg.task_specification.obs == "rgb_state":
            obs = obs.to(self.device, non_blocking=True).unsqueeze(0)
        if self.token_eval:
            from .costgrad import timed_plan
            return timed_plan(self, obs, steps_left, raw_obs)
        if self.cfg.planner.planner_name in ("icem", "grasp") or self.demo:
            if self.device.type == "cuda":
                torch.cuda.synchronize()
                torch.cuda.reset_peak_memory_stats()
            start = time.perf_counter()
        if self.demo == "average":
            proposals = self.index.retrieve(obs["proprio"], self.goal_state["proprio"], count=30)
            n = min(self.planner.num_act_stepped, steps_left or self.planner.horizon)
            result = proposals.mean(dim=1)[:n].cpu()
            if self.device.type == "cuda":
                torch.cuda.synchronize()
            elapsed = time.perf_counter() - start
            if not torch.isfinite(result).all():
                raise ValueError("Nonfinite average")
            self._prev_losses = self._prev_elite_losses_mean = self._prev_elite_losses_std = None
            self._prev_pred_frames_over_iterations = self._predicted_best_encs_over_iterations = None
            self.record(plan_s=elapsed, method=self.demo, model_calls=0)
            return result
        if self.demo and self.demo != "reference":
            self.planner.proposals = self.index.retrieve(obs["proprio"], self.goal_state["proprio"])
            self.planner.restrict = self.demo == "restrict"
        z = self.model.encode(obs, act=True)
        a = self.plan(
            z,
            steps_left=steps_left,
        )
        result = a.cpu()
        if self.demo:
            if self.device.type == "cuda":
                torch.cuda.synchronize()
            elapsed = time.perf_counter() - start
            if not torch.isfinite(result).all():
                raise ValueError("Nonfinite action")
            self.record(plan_s=elapsed, method=self.demo, start=obs["proprio"].flatten().tolist(),
                        goal=self.goal_state["proprio"].flatten().tolist())
        elif self.cfg.planner.planner_name in ("icem", "grasp"):
            metrics = {}
            if self.guide_reach:
                result, metrics = self.apply_reach_feedback(result, raw_obs["proprio"])
            if self.device.type == "cuda":
                torch.cuda.synchronize()
            elapsed = time.perf_counter() - start
            if self.cfg.planner.planner_name == "icem":
                metrics.update(counts=self.planner.counts, best_cost=float(self._prev_losses[-1].item()))
            peak = torch.cuda.max_memory_allocated() if self.device.type == "cuda" else None
            self.record(plan_s=elapsed, peak_bytes=peak, **metrics)
        return result

    def apply_reach_feedback(self, action, proprio):
        action, distance, gain = damp_reach_actions(
            action, proprio, self.hand_target, self.initial_distance, self.preprocessor, goal_feedback=True
        )
        if self.initial_distance is None:
            self.initial_distance = distance
        return action, dict(guide=True, gain=gain, distance=distance)

    def record(self, **metrics):
        with (Path(self.cfg.work_dir) / f"planning-{self.cfg.rank}.jsonl").open("a") as out:
            print(json.dumps(metrics, allow_nan=False), file=out)


def damp_reach_actions(action, proprio, goal, initial_distance, preprocessor, *, goal_feedback=False):
    """Blend planned XYZ commands with zero or a proportional correction near a hand goal."""
    error = goal[-1, :3] - proprio[-1, :3]
    distance = float(error.norm())
    if initial_distance is None:
        initial_distance = distance
    gain = min(1., 2 * distance / initial_distance) if initial_distance else float(distance > 0)
    if gain < 1:
        physical = preprocessor.denormalize_actions(action.reshape(-1, 4))
        physical[:, :3] = physical[:, :3].clamp(-1, 1) * gain
        if goal_feedback and initial_distance:
            # The correction norm equals gain inside the damping region.
            # No simulator state, success threshold or action scale is required.
            physical[:, :3] += (1 - gain) * (2 * error / initial_distance)
        out = preprocessor.normalize_actions(physical)
        out[:, 3] = action.reshape(-1, 4)[:, 3]
        action = out.reshape_as(action)
    return action, distance, gain
