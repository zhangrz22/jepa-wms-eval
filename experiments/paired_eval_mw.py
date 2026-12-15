"""Strictly paired closed-loop MetaWorld evaluation harness (mw-reach-wall / mw-reach, dino-wm / jepa-wm).

Supports:
  --mode manifest : Generate deterministic MetaWorld manifests matching upstream compute_task_distribution.
  --mode paired   : Run strictly paired closed-loop base vs cand evaluation on identical frozen rand_vec.
  --mode report   : Aggregate paired_mw_shard_*.jsonl and compute ep_id-clustered 95% bootstrap CI.
"""
import argparse
import hashlib
import json
import os
import sys
import time
from contextlib import nullcontext
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

# P0 fix: force writable HF datasets cache BEFORE any `datasets` / `make_datasets` import
# so MetaworldHFDataset never attempts to lock a read-only shared cache directory.
_HF_DATASETS_CACHE = Path(os.environ.get("HF_DATASETS_CACHE") or (Path.home() / ".cache/huggingface/datasets"))
_HF_DATASETS_CACHE.mkdir(parents=True, exist_ok=True)
os.environ["HF_DATASETS_CACHE"] = str(_HF_DATASETS_CACHE)
os.environ.setdefault("HF_HUB_OFFLINE", "1")

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
# Populate JEPAWM_* env defaults BEFORE any `src.utils.cluster` / `evals.utils` import,
# since cluster.py caches dataset_paths() from JEPAWM_DSET at module import time.
for _k, _p in {
    "JEPAWM_HOME": REPO_ROOT,
    "JEPAWM_DSET": REPO_ROOT / "datasets",
    "JEPAWM_LOGS": REPO_ROOT / "logs",
    "JEPAWM_CKPT": REPO_ROOT / "checkpoints",
    "DINOV2_LOCAL_REPO": REPO_ROOT / "third_party/dinov2",
}.items():
    os.environ.setdefault(_k, str(_p))
os.environ.setdefault("JEPAWM_OSSCKPT", os.environ["JEPAWM_CKPT"])
_MW_RUNTIME = Path(sys.prefix) / "opt/metaworld-runtime"
if _MW_RUNTIME.is_dir():
    sys.path.insert(0, str(_MW_RUNTIME))
sys.path.insert(0, str(REPO_ROOT))
sys.path.insert(0, str(REPO_ROOT / "jepa-wms"))
sys.path.insert(0, str(REPO_ROOT / "jepa-wms/scripts"))

U32_MOD = 2**32 - 2

# MetaWorld released YAMLs use iterations=15, num_samples=300, num_elites=10, horizon=6, num_act_stepped=3.
MW_PRESETS: Dict[str, Dict[str, Any]] = {
    "baseline": {
        "max_iters": 15,
        "skip_mean_unroll": False,
        "stop_mode": "none",
        "sample_mode": "const",
        "warm_start": False,
    },
    "baseline_15": {
        "max_iters": 15,
        "skip_mean_unroll": False,
        "stop_mode": "none",
        "sample_mode": "const",
        "warm_start": False,
    },
    "fixed_8": {
        "max_iters": 8,
        "skip_mean_unroll": False,
        "stop_mode": "none",
        "sample_mode": "const",
        "warm_start": False,
    },
    "warm_baseline_15": {
        "max_iters": 15,
        "skip_mean_unroll": True,
        "stop_mode": "none",
        "sample_mode": "const",
        "warm_start": True,
        "warm_std_scale": 0.5,
    },
    "diagnostic_15": {
        "max_iters": 15,
        "skip_mean_unroll": True,
        "stop_mode": "none",
        "sample_mode": "const",
        "warm_start": False,
        "diagnostic": True,
    },
    # Stage 4 MetaWorld Closed-Loop Fast FP16 Presets
    "mw_fp16_fast_a_es_warm": {
        "dtype": "fp16",
        "use_sdpa": True,
        "fast_pred": True,
        "compile_mode": "default",
        "max_iters": 15,
        "skip_mean_unroll": True,
        "stop_mode": "std_only",
        "std_tol": 0.30,
        "min_iters": 4,
        "patience": 2,
        "sample_mode": "const",
        "fp32_objective": True,
        "warm_start": True,
        "warm_std_scale": 0.5,
    },
    "mw_fp16_hybrid_warm_K8_S8": {
        "planner_type": "hybrid",
        "dtype": "fp16",
        "use_sdpa": True,
        "fast_pred": True,
        "fp8_cem": False,
        "compile_mode": "default",
        "fp32_objective": False,
        "warm_start": True,
        "warm_std_scale": 0.5,
        "cem_iters_min": 4,
        "cem_iters_max": 8,
        "warm_cem_iters_min": 2,
        "warm_cem_iters_max": 6,
        "handoff_std": 0.55,
        "handoff_rel_imp": 0.12,
        "adam_k": 8,
        "adam_steps": 8,
        "adam_init_mode": "tri_lr",
        "carry_early_best": False,
        "dual_lr_low": 0.020,
        "dual_lr_mid": 0.045,
        "dual_lr_high": 0.075,
        "adam_lr_min_ratio": 0.1,
        "adam_grad_clip": 5.0,
        "adam_early_stop": False,
        "smooth_check_sigma": 0.04,
        "smooth_check_k": 8,
        "restart_plateau_ratio": 0.45,
        "restart_cem_iters": 4,
        "restart_adam_steps": 8,
    },
}


def _all_presets() -> Dict[str, Dict[str, Any]]:
    """Combine MetaWorld presets with AdaptiveCEMPlanner presets (without mutating adaptive_cem.py)."""
    merged: Dict[str, Dict[str, Any]] = {}
    try:
        from experiments.adaptive_cem import PRESETS as BASE_PRESETS

        merged.update(BASE_PRESETS)
    except Exception:
        pass
    try:
        from experiments.hybrid_planner import HYBRID_PRESETS

        merged.update(HYBRID_PRESETS)
    except Exception:
        pass
    merged.update(MW_PRESETS)
    return merged


def parse_spec(raw: str) -> Dict[str, Any]:
    """Parse either a preset name or a JSON object (with optional preset inheritance)."""
    presets = _all_presets()
    raw = raw.strip()
    if raw.startswith("{"):
        spec = json.loads(raw)
        if "preset" in spec:
            preset_name = spec.pop("preset")
            if preset_name not in presets:
                raise ValueError(f"Unknown preset {preset_name!r}; available: {sorted(presets)}")
            base = dict(presets[preset_name])
            base.update(spec)
            spec = base
        return spec
    if raw in presets:
        return dict(presets[raw])
    raise ValueError(f"Unknown spec {raw!r}; pass JSON or one of {sorted(presets)}")


def resolve_spec(spec: Dict[str, Any]) -> Dict[str, Any]:
    presets = _all_presets()
    out = dict(spec)
    while "preset" in out:
        preset_name = out.pop("preset")
        if preset_name not in presets:
            raise ValueError(f"Unknown preset {preset_name!r}; available: {sorted(presets)}")
        base = dict(presets[preset_name])
        base.update(out)
        out = base
    return out


def apply_cli_spec_defaults(
    spec: Dict[str, Any],
    cli_dtype: str,
    cli_use_sdpa: str,
    default_sdpa: Any,
) -> Dict[str, Any]:
    """Apply CLI --dtype and --use_sdpa to a spec unless explicitly overridden inside the JSON spec."""
    out = resolve_spec(spec)
    if "dtype" not in out or out["dtype"] is None:
        out["dtype"] = cli_dtype
    if "use_sdpa" not in out:
        if cli_use_sdpa == "true":
            out["use_sdpa"] = True
        elif cli_use_sdpa == "false":
            out["use_sdpa"] = False
        else:
            out["use_sdpa"] = default_sdpa
    return out


def set_predictor_sdpa(wm_model: Any, use_sdpa: Any) -> int:
    """Toggle use_sdpa on both dino-wm (ViTPredictor) and jepa-wm (VisionTransformerAdaLN).

    Returns the number of attention modules updated.
    """
    if use_sdpa is None:
        return 0
    pred = wm_model.model.predictor
    flag = bool(use_sdpa)
    updated = 0
    # dino-wm: ViTPredictor -> pred.transformer.layers = [[Attention, FeedForward], ...]
    if hasattr(pred, "transformer") and hasattr(pred.transformer, "layers"):
        for attn, _ff in pred.transformer.layers:
            if hasattr(attn, "use_sdpa"):
                attn.use_sdpa = flag
                updated += 1
    # jepa-wm (AdaLN): VisionTransformerAdaLN -> pred.predictor_blocks = [FWAdaLNBlock, ...]
    if hasattr(pred, "predictor_blocks"):
        for blk in pred.predictor_blocks:
            if hasattr(blk, "attn") and hasattr(blk.attn, "use_sdpa"):
                blk.attn.use_sdpa = flag
                updated += 1
    return updated


def get_default_sdpa(wm_model: Any) -> Optional[bool]:
    """Inspect default use_sdpa across both dino-wm and jepa-wm (AdaLN) predictors."""
    pred = wm_model.model.predictor
    if hasattr(pred, "transformer") and hasattr(pred.transformer, "layers") and len(pred.transformer.layers) > 0:
        first_attn = pred.transformer.layers[0][0]
        if hasattr(first_attn, "use_sdpa"):
            return bool(first_attn.use_sdpa)
    if hasattr(pred, "predictor_blocks") and len(pred.predictor_blocks) > 0:
        first_blk = pred.predictor_blocks[0]
        if hasattr(first_blk, "attn") and hasattr(first_blk.attn, "use_sdpa"):
            return bool(first_blk.attn.use_sdpa)
    return None


def autocast_ctx(dtype_name: str):
    import torch

    if dtype_name == "bf16":
        return torch.amp.autocast("cuda", dtype=torch.bfloat16)
    if dtype_name == "fp16":
        return torch.amp.autocast("cuda", dtype=torch.float16)
    return nullcontext()


def slice_shard(items: List[Any], shard_str: str) -> List[Any]:
    idx_s, tot_s = shard_str.split("/")
    idx, tot = int(idx_s), int(tot_s)
    if not (0 <= idx < tot):
        raise ValueError(f"Invalid shard {shard_str!r}: expected 0 <= idx < total")
    return [x for i, x in enumerate(items) if i % tot == idx]


def build_mw_manifest(
    task: str,
    num_episodes: int = 48,
    seed: int = 1,
    num_ranks: int = 8,
    horizon: int = 6,
) -> List[Dict[str, Any]]:
    """Generate a deterministic MetaWorld manifest matching upstream single-task eval.

    Upstream reference:
      - eval.py:314-326:
          seed_shift = horizon * 1000  (horizon_1000 with H=6 -> 6000)
          local_seed = (seed + rank * seed_shift) % (2**32 - 2)
      - planning/utils.py:333-356 (compute_task_distribution):
          For single-task MetaWorld (len(tasks)==1), rank r in [0, num_ranks) receives
          contiguous global episodes [start_ep, end_ep) where:
            episodes_per_rank = num_episodes // num_ranks
            extra = num_episodes % num_ranks
            start_ep = r * episodes_per_rank + min(r, extra)
            end_ep = start_ep + episodes_per_rank + (1 if r < extra else 0)
          and passes GLOBAL ep (`episode_num = episode_idx % num_episodes`, 0..N-1)
          into evaluator.eval(..., ep=ep).
      - plan_evaluator.py:473:
          ep_seed = (local_seed * local_seed + ep * local_seed) % (2**32 - 2)

    With num_ranks=8 (matching 8-GPU node layout and Push-T val96):
      rank 0 -> ep 0..5   (local_seed=1)
      rank 1 -> ep 6..11  (local_seed=6001)
      ...
      rank 7 -> ep 42..47 (local_seed=42001)
    With num_ranks=1:
      rank 0 -> ep 0..47  (local_seed=1, ep_seed=1..48)

    Every episode also gets an independent deterministic planning RNG base seed:
      plan_seed = (20260001 + ep * 1009) % (2**32 - 2)
    """
    if num_episodes <= 0:
        raise ValueError(f"num_episodes must be positive, got {num_episodes}")
    if num_ranks <= 0:
        raise ValueError(f"num_ranks must be positive, got {num_ranks}")

    full_task = task if task.startswith("mw-") else f"mw-{task}"
    seed_shift = int(horizon) * 1000
    episodes_per_rank = num_episodes // num_ranks
    extra_episodes = num_episodes % num_ranks

    entries: List[Dict[str, Any]] = []
    for rank in range(num_ranks):
        start_ep = rank * episodes_per_rank + min(rank, extra_episodes)
        end_ep = start_ep + episodes_per_rank + (1 if rank < extra_episodes else 0)
        local_seed = (seed + rank * seed_shift) % U32_MOD
        for ep_in_rank, ep in enumerate(range(start_ep, end_ep)):
            ep_seed = (local_seed * local_seed + ep * local_seed) % U32_MOD
            plan_seed = (20260001 + ep * 1009) % U32_MOD
            entries.append(
                {
                    "ep_id": ep,
                    "task": full_task,
                    "rank": rank,
                    "ep_in_rank": ep_in_rank,
                    "num_ranks": num_ranks,
                    "seed": seed,
                    "seed_shift": seed_shift,
                    "local_seed": local_seed,
                    "ep_seed": ep_seed,
                    "plan_seed": plan_seed,
                }
            )
    entries.sort(key=lambda e: e["ep_id"])
    assert len(entries) == num_episodes
    assert len({e["ep_seed"] for e in entries}) == num_episodes, "Duplicate ep_seed detected"
    return entries


def build_runtime(task_name: str, model_name: str, device: Any):
    """Load released MetaWorld config, dataset/preprocessor, frozen WM, env, env_expert, and GC_Agent."""
    import benchmark

    # Configure JEPAWM_* and MUJOCO_GL paths BEFORE importing evals.* / src.utils.cluster / mujoco.
    benchmark.configure_paths()
    os.chdir(REPO_ROOT / "jepa-wms")

    from omegaconf import OmegaConf

    from evals.simu_env_planning.envs.init import make_env
    from evals.simu_env_planning.eval import init_module
    from evals.simu_env_planning.planning.common.parser import parse_cfg
    from evals.simu_env_planning.planning.gc_agent import GC_Agent
    from evals.simu_env_planning.planning.utils import set_seed
    from evals.utils import make_datasets

    cfg_dict = benchmark.config_for("metaworld", model_name)
    cfg_dict["task_specification"]["task"] = f"mw-{task_name}"
    if "pretrain_kwargs" in cfg_dict.get("model_kwargs", {}):
        cfg_dict["model_kwargs"]["pretrain_kwargs"]["heads_cfg"] = {}
    cfg_dict["logging"]["optional_plots"] = False
    cfg_dict["logging"]["tqdm_silent"] = True
    cfg_dict["planner"]["decode_each_iteration"] = False
    cfg_dict["folder"] = str(Path(os.environ["JEPAWM_LOGS"]) / "paired_mw_tmp")
    cfg_dict["tag"] = f"paired_mw_{task_name}_{model_name}"

    mk = cfg_dict["model_kwargs"]
    dset, preprocessor = make_datasets(mk["data"], mk["data_aug"], world_size=1, rank=0)
    cfg_dict["frameskip"] = mk["data"]["custom"]["frameskip"]
    cfg_dict["work_dir"] = cfg_dict["folder"]

    model = init_module(
        folder="",
        checkpoint=mk["checkpoint"],
        module_name=mk["module_name"],
        model_kwargs=mk["pretrain_kwargs"],
        wrapper_kwargs=mk["wrapper_kwargs"],
        cfgs_data=mk["data"],
        device=device,
        action_dim=dset.action_dim,
        proprio_dim=dset.proprio_dim,
        preprocessor=preprocessor,
    )

    cfg = parse_cfg(OmegaConf.create(cfg_dict))
    set_seed(cfg.meta.seed)
    cfg.rank = 0
    cfg.world_size = 1
    cfg.device = str(device)
    cfg.local_seed = cfg.meta.seed
    cfg.action_ratio = 1 if cfg.planner.repeat_actskip else (cfg.frameskip // model.action_skip)

    env = make_env(cfg)
    env_expert = make_env(cfg)
    agent = GC_Agent(cfg, model, dset=dset, preprocessor=preprocessor)
    default_sdpa = get_default_sdpa(model)
    return cfg, dset, preprocessor, model, env, env_expert, agent, default_sdpa


def _get_fast_unroll_for_model(model, spec: Dict[str, Any]):
    pred_type = getattr(getattr(model, "model", None), "pred_type", "dino_wm")
    if pred_type == "AdaLN":
        from experiments.fast_adaln_predictor import get_or_create_fast_adaln_unroll

        return get_or_create_fast_adaln_unroll(
            model,
            compile_mode=spec.get("compile_mode", "default"),
            head_align=int(spec.get("head_align", 8)),
            use_kv_cache_h1=bool(spec.get("use_kv_cache_h1", True)),
            dtype_tag=str(spec.get("dtype", "bf16")),
        )
    from experiments.fast_predictor import get_or_create_fast_unroll

    return get_or_create_fast_unroll(
        model,
        compile_mode=spec.get("compile_mode", "default"),
        align_to=int(spec.get("align_to", 16)),
        use_kv_cache_h1=bool(spec.get("use_kv_cache_h1", True)),
        dtype_tag=str(spec.get("dtype", "bf16")),
    )


def install_planner(cfg, agent, model, spec: Dict[str, Any], default_sdpa: Any):
    """Install a fresh planner for a paired MetaWorld arm."""
    from experiments.adaptive_cem import AdaptiveCEMPlanner
    from experiments.hybrid_planner import HybridCEMAdamPlanner

    spec = resolve_spec(spec)
    use_sdpa = spec.get("use_sdpa", default_sdpa)
    set_predictor_sdpa(model, use_sdpa)
    if spec.get("planner_type") == "native_icem":
        agent.planner = agent.make_icem_planner(spec["icem_config"], spec.get("eval_chunk_size"))
        return agent.planner

    fast_unroll = None
    if spec.get("fast_pred", False):
        fast_unroll = _get_fast_unroll_for_model(model, spec)

    if spec.get("planner_type") == "hybrid":
        planner = HybridCEMAdamPlanner(
            unroll=model.unroll,
            action_dim=model.action_dim,
            action_masks=None,
            local_generator=agent.local_gpu_generator,
            decode_unroll=model.decode_unroll,
            exp_cfg=spec,
            wm_model=model,
            fast_unroll=fast_unroll,
            cem_unroll=fast_unroll,
            restart_cem_unroll=fast_unroll,
            **cfg.planner,
        )
    else:
        planner = AdaptiveCEMPlanner(
            unroll=model.unroll,
            action_dim=model.action_dim,
            action_masks=None,
            local_generator=agent.local_gpu_generator,
            decode_unroll=model.decode_unroll,
            exp_cfg=spec,
            wm_model=model,
            **cfg.planner,
        )
        if fast_unroll is not None:
            def _fast_unroll_wrapper(z, act_suffix=None, debug=False, _p=planner, _fu=fast_unroll, _diag=bool(spec.get("diagnostic", False))):
                use_final = (not _diag) and (not getattr(_p.objective, "sum_all_diffs", False))
                return _fu.unroll(z, act_suffix=act_suffix, return_final_only=use_final, debug=debug)
            planner.unroll = _fast_unroll_wrapper
    agent.planner = planner
    return planner


def prepare_mw_episode(cfg, env, env_expert, agent, ep: Dict[str, Any]) -> Dict[str, Any]:
    """Exact replica of PlanEvaluator.eval + set_episode + get_goal_state_mw for a fixed ep_seed.

    Unfreezes rand_vec, samples rand_vec from ep_seed via reset_warmup, runs the MetaWorld scripted
    expert policy once on env_expert to obtain goal_obs and state_g, and freezes task_data onto env
    so both paired arms start from the bit-exact same rand_vec.
    """
    import torch
    from metaworld import _encode_task

    from evals.simu_env_planning.envs.metaworld import task_name_to_policy
    from evals.simu_env_planning.planning.utils import make_td

    ep_seed = int(ep["ep_seed"])

    unwrapped = env.proprio_env.unwrapped
    unwrapped._freeze_rand_vec = False
    unwrapped.seeded_rand_vec = True
    env.seed(ep_seed)
    env.reset_warmup(seed=ep_seed)

    env_cls = type(unwrapped)
    rand_vec = np.array(unwrapped._last_rand_vec, copy=True)
    task_data = _encode_task(
        "mw-reach",  # any task works; metaworld only inspects env_cls
        {
            "rand_vec": rand_vec,
            "env_cls": env_cls.__bases__[0],
            "partially_observable": False,
        },
    )

    # Freeze identical rand_vec on both env_expert and env, then run scripted expert once.
    env_expert.set_task(task_data)
    env.set_task(task_data)
    exp_obs, exp_info = env_expert.reset()
    policy = task_name_to_policy(cfg.task_specification.task)()

    done = False
    expert_reward = 0.0
    last_td = make_td(exp_obs, exp_info)
    last_info = exp_info
    while not done:
        exp_act = torch.tensor(np.expand_dims(policy.get_action(last_info["state"]), axis=0))
        obses, rewards, dones, infos = env_expert.step_multiple(exp_act)
        expert_reward += sum(float(r) for r in rewards)
        done = bool(dones[-1])
        last_td = make_td(obses[-1], infos[-1])
        last_info = infos[-1]

    goal_obs = last_td
    if goal_obs["visual"].shape[0] > agent.model.tubelet_size_enc:
        goal_obs = goal_obs.clone()
        goal_obs["visual"] = goal_obs["visual"][-agent.model.tubelet_size_enc :]
    state_g = np.array(last_info["state"], copy=True)
    expert_success = bool(last_info["success"])

    return {
        "ep_seed": ep_seed,
        "rand_vec": rand_vec,
        "task_data": task_data,
        "goal_obs": goal_obs,
        "state_g": state_g,
        "expert_success": expert_success,
        "expert_reward": float(expert_reward),
    }


def warmup_gpu(
    cfg,
    agent,
    model,
    env,
    ep_bundle: Dict[str, Any],
    ep: Dict[str, Any],
    specs: List[Dict[str, Any]],
    default_sdpa: Any,
) -> None:
    """Warm up BOTH base_spec and cand_spec independently using each spec's own batch sizes."""
    import torch

    from evals.simu_env_planning.planning.utils import make_td
    from evals.utils import prepare_obs

    goal_prepared = prepare_obs(cfg.task_specification.obs, ep_bundle["goal_obs"])

    for spec in specs:
        warm_spec = resolve_spec(spec)
        if warm_spec.get("planner_type") == "hybrid":
            warm_spec["cem_iters"] = 2
            warm_spec["cem_iters_min"] = 2
            warm_spec["cem_iters_max"] = 2
            warm_spec["warm_cem_iters_min"] = 2
            warm_spec["warm_cem_iters_max"] = 2
            warm_spec["adam_steps"] = min(2, int(warm_spec.get("adam_steps", 2)))
            warm_spec["adam_early_stop"] = False
            warm_spec["restart_plateau_ratio"] = 0.0
        else:
            orig_max_iters = int(warm_spec.get("max_iters", cfg.planner.iterations))
            warm_spec["max_iters"] = min(3, orig_max_iters)
            warm_spec["diagnostic"] = False
        dtype_name = warm_spec.get("dtype", "fp32")

        env.set_task(ep_bundle["task_data"])
        init_obs_raw, init_info = env.reset_warmup(seed=int(ep["ep_seed"]))
        td = make_td(init_obs_raw, init_info)
        obs_prepared = prepare_obs(cfg.task_specification.obs, td)

        planner = install_planner(cfg, agent, model, warm_spec, default_sdpa)
        planner.reset_episode_state()

        # Always encode goal in FP32 so paired arms share bit-identical target_enc
        with torch.no_grad():
            agent.set_goal(goal_prepared)

        if not cfg.planner.repeat_actskip:
            steps_left = max((env.steps_left() + 1) * agent.model.action_skip // cfg.frameskip, 1)
        else:
            steps_left = max(env.steps_left() + 1, 1)

        # Exercise cold replan 0, warm-started replan 1, and shorter MetaWorld tail horizons (H=5, 2) outside timing.
        warm_horizons = [steps_left, steps_left]
        if warm_spec.get("fast_pred", False) or warm_spec.get("planner_type") == "native_icem":
            for tail_h in (5, 2):
                if int(cfg.planner.horizon) > tail_h:
                    warm_horizons.append(tail_h)
        for rep_i, w_steps in enumerate(warm_horizons):
            replan_seed = (int(ep["plan_seed"]) + rep_i * 10007) % U32_MOD
            agent.local_gpu_generator.manual_seed(replan_seed)
            torch.cuda.synchronize()
            with torch.no_grad(), autocast_ctx(dtype_name):
                _ = agent.act(obs_prepared, steps_left=w_steps)
            torch.cuda.synchronize()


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


def run_mw_episode_arm(
    cfg,
    agent,
    model,
    preprocessor,
    env,
    ep_bundle: Dict[str, Any],
    ep: Dict[str, Any],
    spec: Dict[str, Any],
    default_sdpa: Any,
) -> Tuple[Dict[str, Any], np.ndarray]:
    """Execute one full closed-loop MetaWorld episode for a single arm spec with CUDA-synced timing."""
    import torch
    from einops import rearrange

    from evals.simu_env_planning.planning.utils import make_td
    from evals.utils import prepare_obs

    spec = resolve_spec(spec)
    ep_seed = int(ep["ep_seed"])
    plan_seed = int(ep["plan_seed"])
    dtype_name = spec.get("dtype", "fp32")

    # Re-assert frozen task_data and reset_warmup so both arms start from bit-identical state.
    env.set_task(ep_bundle["task_data"])
    init_obs_raw, init_info = env.reset_warmup(seed=ep_seed)
    init_state = np.array(init_info["state"], copy=True)
    td = make_td(init_obs_raw, init_info)

    # Install planner and reset warm-start state ONCE per episode (never inside act()).
    planner = install_planner(cfg, agent, model, spec, default_sdpa)
    planner.reset_episode_state()

    goal_prepared = prepare_obs(cfg.task_specification.obs, ep_bundle["goal_obs"])
    # Always encode goal in FP32 so paired bf16 base vs fp16 cand share bit-identical target_enc
    with torch.no_grad():
        agent.set_goal(goal_prepared)
    torch.cuda.reset_peak_memory_stats()

    state_g = ep_bundle["state_g"]
    done = False
    replan_idx = 0
    ep_reward = 0.0
    total_act_time_s = 0.0
    total_iters = 0
    total_candidates = 0
    total_pred_steps = 0
    total_env_steps = 0
    final_success = False
    any_step_success = False
    final_state_dist = float("nan")
    replan_records: List[Dict[str, Any]] = []
    actions_hash = hashlib.sha256()
    damp = spec.get("damp_reach", False)
    if damp and (cfg.task_specification.task not in ("mw-reach", "mw-reach-wall")
                 or cfg.task_specification.obs != "rgb_state" or env.action_dim != 4):
        raise ValueError("Reach damping requires XYZ + gripper actions and observed hand position")
    initial_distance = None

    while not done:
        elapsed_before = int(env.elapsed_steps())
        if not cfg.planner.repeat_actskip:
            plan_steps_left = max((env.steps_left() + 1) * agent.model.action_skip // cfg.frameskip, 1)
        else:
            plan_steps_left = max(env.steps_left() + 1, 1)
        plan_length = min(int(cfg.planner.horizon), int(plan_steps_left))

        obs_prepared = prepare_obs(cfg.task_specification.obs, td)
        replan_seed = (plan_seed + replan_idx * 10007) % U32_MOD
        agent.local_gpu_generator.manual_seed(replan_seed)

        torch.cuda.synchronize()
        t0 = time.perf_counter()
        with torch.no_grad(), autocast_ctx(dtype_name):
            action = agent.act(obs_prepared, steps_left=plan_steps_left)
        if damp:
            action, distance, gain = damp_reach_actions(
                action, obs_prepared["proprio"], goal_prepared["proprio"], initial_distance, preprocessor,
                goal_feedback=spec.get("goal_feedback", False))
            if initial_distance is None:
                initial_distance = distance
        torch.cuda.synchronize()
        act_time_s = time.perf_counter() - t0
        meta = dict(planner.last_plan_meta)

        planned = action.detach().contiguous().cpu()
        if not torch.isfinite(planned).all():
            raise ValueError(f"Nonfinite action at replan {replan_idx}")
        actions_hash.update(planned.numpy().tobytes())
        act_exec = rearrange(planned, "t (f d) -> (t f) d", d=env.action_dim)
        if cfg.planner.repeat_actskip:
            act_exec = act_exec.repeat_interleave(agent.model.action_skip, dim=0)
        if preprocessor is not None:
            act_exec = preprocessor.denormalize_actions(act_exec)

        obses, rewards, dones, infos = env.step_multiple(act_exec)
        ep_reward += sum(float(r) for r in rewards)
        total_env_steps += len(obses)
        done = bool(dones[-1])

        if any(bool(inf["success"]) for inf in infos):
            any_step_success = True

        # Exact upstream success evaluation (plan_evaluator.py:218-232)
        if (
            any(pref in cfg.task_specification.task for pref in ["mw", "robocasa"])
            and cfg.task_specification.succ_def == "simu"
        ):
            step_success = bool(infos[-1]["success"])
            step_state_dist = float(np.linalg.norm(state_g - infos[-1]["state"]))
        else:
            eval_results = env.eval_state(state_g, infos[-1]["state"])
            step_success = bool(eval_results["success"])
            step_state_dist = float(eval_results["state_dist"])

        final_success = step_success
        final_state_dist = step_state_dist
        if step_success and cfg.task_specification.done_at_succ:
            done = True

        td = make_td(obses[-1], infos[-1])

        iters_run = int(meta["iters_run"])
        cands = int(meta["total_candidates"])
        psteps = int(meta["total_pred_steps"])
        total_act_time_s += act_time_s
        total_iters += iters_run
        total_candidates += cands
        total_pred_steps += psteps

        replan_records.append(
            {
                "replan_idx": replan_idx,
                "replan_seed": replan_seed,
                "spectral_steps": meta.get("spectral_steps"),
                "cem_iters": meta.get("cem_iters"),
                "adam_steps_run": meta.get("adam_steps_run"),
                "did_restart": meta.get("did_restart", False),
                "elite_handoff": meta.get("elite_handoff", False),
                "elapsed_steps": elapsed_before,
                "plan_steps_left": int(plan_steps_left),
                "plan_length": int(plan_length),
                "steps_executed": int(len(obses)),
                "act_time_s": float(act_time_s),
                "iters_run": iters_run,
                "total_candidates": cands,
                "total_pred_steps": psteps,
                "stop_reason": meta["stop_reason"],
                "final_elite_mean": meta.get("final_elite_mean"),
                "final_std_mean": meta.get("final_std_mean"),
            }
        )
        for key in ("icem_counts", "cached_candidates", "adam_last_gain"):
            if key in meta:
                replan_records[-1][key] = meta[key]
        if damp:
            replan_records[-1].update(hand_distance=distance, translation_gain=gain)
        replan_idx += 1

    num_replans = len(replan_records)
    arm_result = {
        "action_sha256": actions_hash.hexdigest(),
        "success": bool(final_success),
        "any_step_success": bool(any_step_success),
        "ep_reward": float(ep_reward),
        "state_dist": float(final_state_dist),
        "total_env_steps": int(total_env_steps),
        "total_act_time_s": float(total_act_time_s),
        "num_replans": int(num_replans),
        "mean_replan_time_s": float(total_act_time_s / max(num_replans, 1)),
        "total_iters": int(total_iters),
        "total_candidates": int(total_candidates),
        "total_pred_steps": int(total_pred_steps),
        "peak_vram_gb": float(torch.cuda.max_memory_allocated() / 1e9),
        "replans": replan_records,
    }
    return arm_result, init_state


def summarize_mw_records(
    records: List[Dict[str, Any]],
    n_boot: int = 10000,
    seed: int = 0,
) -> Dict[str, Any]:
    """Compute paired closed-loop MetaWorld metrics and ep_id-clustered 95% bootstrap CI."""
    if not records:
        raise ValueError("Cannot summarize empty record list")

    # Cluster by ep_id (48 independent MetaWorld episodes -> 48 independent clusters).
    by_ep: Dict[int, List[Tuple[int, int]]] = {}
    for r in records:
        by_ep.setdefault(int(r["ep_id"]), []).append(
            (int(bool(r["base"]["success"])), int(bool(r["cand"]["success"])))
        )
    ep_ids = sorted(by_ep.keys())
    clusters = [by_ep[e] for e in ep_ids]
    n_clusters = len(clusters)

    base_sums = np.array([sum(x[0] for x in c) for c in clusters], dtype=np.float64)
    cand_sums = np.array([sum(x[1] for x in c) for c in clusters], dtype=np.float64)
    counts = np.array([len(c) for c in clusters], dtype=np.float64)

    rng = np.random.default_rng(seed)
    idx = rng.integers(0, n_clusters, size=(n_boot, n_clusters))
    boot_base = base_sums[idx].sum(axis=1) / counts[idx].sum(axis=1)
    boot_cand = cand_sums[idx].sum(axis=1) / counts[idx].sum(axis=1)
    diffs_pp = (boot_cand - boot_base) * 100.0
    ci95_lo_pp, ci95_hi_pp = np.percentile(diffs_pp, [2.5, 97.5])

    total_n = len(records)
    base_success = sum(int(bool(r["base"]["success"])) for r in records)
    cand_success = sum(int(bool(r["cand"]["success"])) for r in records)
    expert_success = sum(int(bool(r.get("expert_success", False))) for r in records)
    delta_success_pp = (cand_success - base_success) / total_n * 100.0

    # Per-episode timing & paired speedup
    ep_base_times = np.array([float(r["base"]["total_act_time_s"]) for r in records], dtype=np.float64)
    ep_cand_times = np.array([float(r["cand"]["total_act_time_s"]) for r in records], dtype=np.float64)
    ep_ratios = ep_base_times / ep_cand_times

    # Per-replan timing & paired speedup (paired by matching replan_idx within each episode)
    replan_base_all: List[float] = []
    replan_cand_all: List[float] = []
    replan_paired_ratios: List[float] = []
    replan0_ratios: List[float] = []
    replan_warm_ratios: List[float] = []

    for r in records:
        b_reps = r["base"].get("replans", [])
        c_reps = r["cand"].get("replans", [])
        replan_base_all.extend(float(x["act_time_s"]) for x in b_reps)
        replan_cand_all.extend(float(x["act_time_s"]) for x in c_reps)
        for rep_i, (br, cr) in enumerate(zip(b_reps, c_reps)):
            ratio = float(br["act_time_s"]) / float(cr["act_time_s"])
            replan_paired_ratios.append(ratio)
            if rep_i == 0:
                replan0_ratios.append(ratio)
            else:
                replan_warm_ratios.append(ratio)

    replan_base_arr = np.array(replan_base_all, dtype=np.float64)
    replan_cand_arr = np.array(replan_cand_all, dtype=np.float64)
    replan_ratios_arr = np.array(replan_paired_ratios, dtype=np.float64)

    # Replan / iter / candidate / pred_step aggregates
    base_total_replans = sum(int(r["base"]["num_replans"]) for r in records)
    cand_total_replans = sum(int(r["cand"]["num_replans"]) for r in records)
    base_total_iters = sum(int(r["base"]["total_iters"]) for r in records)
    cand_total_iters = sum(int(r["cand"]["total_iters"]) for r in records)
    base_total_cands = sum(int(r["base"]["total_candidates"]) for r in records)
    cand_total_cands = sum(int(r["cand"]["total_candidates"]) for r in records)
    base_total_psteps = sum(int(r["base"]["total_pred_steps"]) for r in records)
    cand_total_psteps = sum(int(r["cand"]["total_pred_steps"]) for r in records)

    base_vrams = [float(r["base"]["peak_vram_gb"]) for r in records if r["base"].get("peak_vram_gb") is not None]
    cand_vrams = [float(r["cand"]["peak_vram_gb"]) for r in records if r["cand"].get("peak_vram_gb") is not None]
    base_any_succ = sum(int(bool(r["base"].get("any_step_success", False))) for r in records)
    cand_any_succ = sum(int(bool(r["cand"].get("any_step_success", False))) for r in records)
    base_dists = [float(r["base"]["state_dist"]) for r in records if r["base"].get("state_dist") is not None]
    cand_dists = [float(r["cand"]["state_dist"]) for r in records if r["cand"].get("state_dist") is not None]

    both_succ = [int(r["ep_id"]) for r in records if r["base"]["success"] and r["cand"]["success"]]
    both_fail = [int(r["ep_id"]) for r in records if (not r["base"]["success"]) and (not r["cand"]["success"])]
    lost = [int(r["ep_id"]) for r in records if r["base"]["success"] and (not r["cand"]["success"])]
    gained = [int(r["ep_id"]) for r in records if (not r["base"]["success"]) and r["cand"]["success"]]

    ep_median_speedup = float(np.median(ep_ratios))

    return {
        "task": records[0].get("task"),
        "model": records[0].get("model"),
        "base_spec": records[0].get("base_spec"),
        "cand_spec": records[0].get("cand_spec"),
        "n_episodes": total_n,
        "n_clusters": n_clusters,
        "expert_success": expert_success,
        "expert_success_rate_pct": expert_success / total_n * 100.0,
        "base_success": base_success,
        "base_success_rate_pct": base_success / total_n * 100.0,
        "cand_success": cand_success,
        "cand_success_rate_pct": cand_success / total_n * 100.0,
        "delta_success_pp": float(delta_success_pp),
        "ci95_lo_pp": float(ci95_lo_pp),
        "ci95_hi_pp": float(ci95_hi_pp),
        "ep_median_speedup": ep_median_speedup,
        "median_speedup": ep_median_speedup,
        "ep_mean_speedup": float(np.mean(ep_ratios)),
        "ep_p25_speedup": float(np.percentile(ep_ratios, 25)),
        "ep_p75_speedup": float(np.percentile(ep_ratios, 75)),
        "n_paired_replans": int(len(replan_paired_ratios)),
        "replan_paired_median_speedup": float(np.median(replan_ratios_arr)) if len(replan_ratios_arr) else None,
        "replan_paired_mean_speedup": float(np.mean(replan_ratios_arr)) if len(replan_ratios_arr) else None,
        "replan_paired_p25_speedup": float(np.percentile(replan_ratios_arr, 25)) if len(replan_ratios_arr) else None,
        "replan_paired_p75_speedup": float(np.percentile(replan_ratios_arr, 75)) if len(replan_ratios_arr) else None,
        "replan0_median_speedup": float(np.median(replan0_ratios)) if replan0_ratios else None,
        "replan_warm_median_speedup": float(np.median(replan_warm_ratios)) if replan_warm_ratios else None,
        "ep_base_act_p50_s": float(np.median(ep_base_times)),
        "ep_base_act_p95_s": float(np.percentile(ep_base_times, 95)),
        "ep_cand_act_p50_s": float(np.median(ep_cand_times)),
        "ep_cand_act_p95_s": float(np.percentile(ep_cand_times, 95)),
        "replan_base_p50_s": float(np.median(replan_base_arr)) if len(replan_base_arr) else None,
        "replan_base_p95_s": float(np.percentile(replan_base_arr, 95)) if len(replan_base_arr) else None,
        "replan_cand_p50_s": float(np.median(replan_cand_arr)) if len(replan_cand_arr) else None,
        "replan_cand_p95_s": float(np.percentile(replan_cand_arr, 95)) if len(replan_cand_arr) else None,
        "base_avg_replans": float(base_total_replans / total_n),
        "cand_avg_replans": float(cand_total_replans / total_n),
        "base_avg_iters_per_replan": float(base_total_iters / max(base_total_replans, 1)),
        "cand_avg_iters_per_replan": float(cand_total_iters / max(cand_total_replans, 1)),
        "base_avg_candidates_per_replan": float(base_total_cands / max(base_total_replans, 1)),
        "cand_avg_candidates_per_replan": float(cand_total_cands / max(cand_total_replans, 1)),
        "base_avg_pred_steps_per_replan": float(base_total_psteps / max(base_total_replans, 1)),
        "cand_avg_pred_steps_per_replan": float(cand_total_psteps / max(cand_total_replans, 1)),
        "pred_step_ratio": float(base_total_psteps / max(cand_total_psteps, 1)),
        "base_any_step_success": int(base_any_succ),
        "base_any_step_success_rate_pct": float(base_any_succ / total_n * 100.0),
        "cand_any_step_success": int(cand_any_succ),
        "cand_any_step_success_rate_pct": float(cand_any_succ / total_n * 100.0),
        "base_mean_ep_reward": float(np.mean([float(r["base"]["ep_reward"]) for r in records])),
        "cand_mean_ep_reward": float(np.mean([float(r["cand"]["ep_reward"]) for r in records])),
        "base_mean_state_dist": float(np.mean(base_dists)) if base_dists else None,
        "cand_mean_state_dist": float(np.mean(cand_dists)) if cand_dists else None,
        "base_peak_vram_max_gb": float(max(base_vrams)) if base_vrams else None,
        "base_peak_vram_p50_gb": float(np.median(base_vrams)) if base_vrams else None,
        "cand_peak_vram_max_gb": float(max(cand_vrams)) if cand_vrams else None,
        "cand_peak_vram_p50_gb": float(np.median(cand_vrams)) if cand_vrams else None,
        "both_succ": len(both_succ),
        "both_fail": len(both_fail),
        "gained_count": len(gained),
        "lost_count": len(lost),
        "gained_ep_ids": gained,
        "lost_ep_ids": lost,
        "pass_speedup_1_5x": bool(ep_median_speedup >= 1.5),
        "pass_ci_gt_minus3pp": bool(ci95_lo_pp > -3.0),
        "pass_all": bool((ep_median_speedup >= 1.5) and (ci95_lo_pp > -3.0)),
    }


def cmd_manifest(args):
    entries = build_mw_manifest(
        task=args.task,
        num_episodes=args.num_episodes,
        seed=args.seed,
        num_ranks=args.num_ranks,
        horizon=args.horizon,
    )
    if args.out:
        out_path = Path(args.out)
    else:
        logs_root = Path(os.environ.get("JEPAWM_LOGS", REPO_ROOT / "logs"))
        task_slug = args.task.replace("-", "_")
        out_path = logs_root / "manifests" / f"mw_{task_slug}_ep{args.num_episodes}.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(entries, indent=2) + "\n")
    print(
        f"Wrote {out_path} ({len(entries)} eps, task=mw-{args.task}, "
        f"seed={args.seed}, num_ranks={args.num_ranks}, horizon={args.horizon})"
    )


def cmd_paired(args):
    import torch

    if not args.manifest:
        raise SystemExit("--manifest is required for --mode paired")
    if not args.out_dir:
        raise SystemExit("--out_dir is required for --mode paired")

    device = torch.device("cuda:0")
    cfg, dset, preprocessor, model, env, env_expert, agent, default_sdpa = build_runtime(
        args.task, args.model, device
    )

    manifest = json.loads(Path(args.manifest).read_text())
    expected_task = f"mw-{args.task}"
    if manifest and "task" in manifest[0] and manifest[0]["task"] != expected_task:
        raise ValueError(
            f"Manifest task mismatch: manifest has {manifest[0]['task']!r}, expected {expected_task!r}"
        )
    if args.max_episodes > 0:
        manifest = manifest[: args.max_episodes]
    eps = slice_shard(manifest, args.shard)

    base_spec = apply_cli_spec_defaults(parse_spec(args.base_spec), args.dtype, args.use_sdpa, default_sdpa)
    cand_spec = apply_cli_spec_defaults(parse_spec(args.cand_spec), args.dtype, args.use_sdpa, default_sdpa)

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    shard_tag = args.shard.replace("/", "of")
    out_path = out_dir / f"paired_mw_shard_{shard_tag}.jsonl"

    if not eps:
        out_path.write_text("")
        print(f"[PAIR-MW {args.shard}] No episodes assigned; wrote empty {out_path}", flush=True)
        return

    first_bundle = prepare_mw_episode(cfg, env, env_expert, agent, eps[0])
    warmup_gpu(cfg, agent, model, env, first_bundle, eps[0], [base_spec, cand_spec], default_sdpa)

    with out_path.open("w") as f:
        for k, ep in enumerate(eps):
            ep_bundle = first_bundle if k == 0 else prepare_mw_episode(cfg, env, env_expert, agent, ep)
            order = ("base", "cand") if (int(ep["ep_id"]) % 2 == 0) else ("cand", "base")
            out_pair: Dict[str, Dict[str, Any]] = {}
            init_states: Dict[str, np.ndarray] = {}
            for tag in order:
                sp = base_spec if tag == "base" else cand_spec
                arm_res, arm_init_state = run_mw_episode_arm(
                    cfg, agent, model, preprocessor, env, ep_bundle, ep, sp, default_sdpa
                )
                out_pair[tag] = arm_res
                init_states[tag] = arm_init_state

            assert np.array_equal(
                init_states["base"], init_states["cand"]
            ), f"Episode {ep['ep_id']}: base and cand started from different init_state!"

            rec = {
                "ep_id": int(ep["ep_id"]),
                "task": cfg.task_specification.task,
                "model": args.model,
                "rank": int(ep.get("rank", 0)),
                "ep_seed": int(ep["ep_seed"]),
                "plan_seed": int(ep["plan_seed"]),
                "order": list(order),
                "expert_success": bool(ep_bundle["expert_success"]),
                "expert_reward": float(ep_bundle["expert_reward"]),
                "base_spec": base_spec,
                "cand_spec": cand_spec,
                "base": out_pair["base"],
                "cand": out_pair["cand"],
            }
            f.write(json.dumps(rec) + "\n")
            f.flush()

            ep_sp = out_pair["base"]["total_act_time_s"] / out_pair["cand"]["total_act_time_s"]
            cand_avg_it = out_pair["cand"]["total_iters"] / max(out_pair["cand"]["num_replans"], 1)
            print(
                f"[PAIR-MW {args.task}/{args.model} {args.shard} {k + 1:2d}/{len(eps)}] "
                f"ep={ep['ep_id']:2d} exp={int(ep_bundle['expert_success'])} | "
                f"base={out_pair['base']['total_act_time_s']:5.2f}s(s={int(out_pair['base']['success'])}, "
                f"rep={out_pair['base']['num_replans']}) vs "
                f"cand={out_pair['cand']['total_act_time_s']:5.2f}s(s={int(out_pair['cand']['success'])}, "
                f"rep={out_pair['cand']['num_replans']}, it/rep={cand_avg_it:4.1f}, "
                f"cands={out_pair['cand']['total_candidates']:5d}) | speedup={ep_sp:.2f}x",
                flush=True,
            )


def cmd_report(args):
    if not args.out_dir:
        raise SystemExit("--out_dir is required for --mode report")
    out_dir = Path(args.out_dir)
    files = sorted(out_dir.glob("paired_mw_shard_*.jsonl"))
    if not files:
        raise SystemExit(f"No paired_mw_shard_*.jsonl in {out_dir}")
    records: List[Dict[str, Any]] = []
    seen = set()
    for p in files:
        for line in p.read_text().splitlines():
            if not line.strip():
                continue
            r = json.loads(line)
            ep_id = int(r["ep_id"])
            assert ep_id not in seen, f"Duplicate ep_id {ep_id}"
            seen.add(ep_id)
            records.append(r)
    records.sort(key=lambda r: int(r["ep_id"]))
    if args.expected_n and len(records) != args.expected_n:
        raise SystemExit(f"Expected {args.expected_n} episodes, found {len(records)}")

    summary = summarize_mw_records(records, n_boot=args.n_boot, seed=args.boot_seed)
    summary_path = out_dir / "summary.json"
    summary_path.write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps(summary, indent=2))


def build_arg_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        description="Strictly paired closed-loop MetaWorld evaluation harness (AdaptiveCEMPlanner)."
    )
    p.add_argument("--mode", choices=["manifest", "paired", "report"], required=True)
    p.add_argument("--task", choices=["reach-wall", "reach"], default="reach-wall")
    p.add_argument("--model", choices=["dino-wm", "jepa-wm"], default="dino-wm")

    # Manifest options
    p.add_argument("--num_episodes", type=int, default=48)
    p.add_argument("--seed", type=int, default=1)
    p.add_argument("--num_ranks", type=int, default=8, help="Logical ranks matching compute_task_distribution (8 or 1)")
    p.add_argument("--horizon", type=int, default=6, help="Planning horizon H for horizon_1000 seed_shift")
    p.add_argument("--out", default="", help="Output path for --mode manifest")

    # Paired options
    p.add_argument("--manifest", default="")
    p.add_argument("--out_dir", default="")
    p.add_argument("--shard", default="0/1")
    p.add_argument("--dtype", choices=["fp32", "bf16", "fp16"], default="bf16")
    p.add_argument("--use_sdpa", choices=["default", "true", "false"], default="default")
    p.add_argument("--base_spec", default="baseline_15")
    p.add_argument("--cand_spec", default="fixed_8")
    p.add_argument("--max_episodes", type=int, default=0, help="Optional cap on manifest episodes (0 = all)")

    # Report options
    p.add_argument("--expected_n", type=int, default=0)
    p.add_argument("--n_boot", type=int, default=10000)
    p.add_argument("--boot_seed", type=int, default=0)
    return p


def main():
    args = build_arg_parser().parse_args()
    if args.mode == "manifest":
        cmd_manifest(args)
    elif args.mode == "paired":
        cmd_paired(args)
    elif args.mode == "report":
        cmd_report(args)


if __name__ == "__main__":
    main()
