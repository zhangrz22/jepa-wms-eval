"""Paired evaluation & Stage-2 diagnostic runner for Push-T (fixed manifests, CUDA-synced GC_Agent.act)."""
import argparse
import json
import os
import sys
import time
from contextlib import nullcontext
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np
import torch
from einops import rearrange
from omegaconf import OmegaConf

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))
sys.path.insert(0, str(REPO_ROOT / "jepa-wms"))
sys.path.insert(0, str(REPO_ROOT / "jepa-wms/scripts"))

import benchmark
from evals.simu_env_planning.planning.common.parser import parse_cfg
from evals.simu_env_planning.planning.gc_agent import GC_Agent
from evals.simu_env_planning.planning.planning.planner import CEMPlanner
from experiments.adaptive_cem import PRESETS, AdaptiveCEMPlanner
from experiments.fast_adaln_predictor import get_or_create_fast_adaln_unroll
from experiments.fast_predictor import get_or_create_fast_unroll
from experiments.fp8_linear import get_or_create_fast_fp8_unroll
from experiments.hybrid_planner import HYBRID_PRESETS, HybridCEMAdamPlanner
from research.adaptive_precision.boundary import configure as configure_icem
from research.search_variants.variants import configure as configure_search

ALL_PRESETS = {**PRESETS, **HYBRID_PRESETS}


def parse_spec(raw: str) -> Dict[str, Any]:
    """Parse either a preset name or a JSON object (with optional preset inheritance)."""
    raw = raw.strip()
    if raw.startswith("{"):
        spec = json.loads(raw)
        return resolve_spec(spec)
    if raw in ALL_PRESETS:
        return resolve_spec(dict(ALL_PRESETS[raw]))
    raise ValueError(f"Unknown spec {raw!r}; pass JSON or one of {sorted(ALL_PRESETS)}")


def set_predictor_sdpa(wm_model, use_sdpa: Any):
    """Toggle use_sdpa on both ViTPredictor (dino-wm) and VisionTransformerAdaLN (jepa-wm)."""
    if use_sdpa is None:
        return
    pred = wm_model.model.predictor
    if hasattr(pred, "transformer") and hasattr(pred.transformer, "layers"):
        for attn, _ff in pred.transformer.layers:
            if hasattr(attn, "use_sdpa"):
                attn.use_sdpa = bool(use_sdpa)
    if hasattr(pred, "predictor_blocks"):
        for blk in pred.predictor_blocks:
            if hasattr(blk, "attn") and hasattr(blk.attn, "use_sdpa"):
                blk.attn.use_sdpa = bool(use_sdpa)


def get_default_sdpa(wm_model) -> Any:
    pred = wm_model.model.predictor
    if hasattr(pred, "transformer") and hasattr(pred.transformer, "layers"):
        first_attn = pred.transformer.layers[0][0]
        if hasattr(first_attn, "use_sdpa"):
            return bool(first_attn.use_sdpa)
    if hasattr(pred, "predictor_blocks") and len(pred.predictor_blocks) > 0:
        first_attn = getattr(pred.predictor_blocks[0], "attn", None)
        if first_attn is not None and hasattr(first_attn, "use_sdpa"):
            return bool(first_attn.use_sdpa)
    return None


def autocast_ctx(dtype_name: str):
    if dtype_name == "bf16":
        return torch.amp.autocast("cuda", dtype=torch.bfloat16)
    if dtype_name == "fp16":
        return torch.amp.autocast("cuda", dtype=torch.float16)
    return nullcontext()


def prepare_obs(obs_type, td):
    # The simulation stack brings in video, plotting and dataset dependencies.
    from evals.utils import prepare_obs as prepare
    return prepare(obs_type, td)


def build_runtime(model_name: str, device: torch.device):
    """Load released Push-T config, dataset, frozen model, env, and GC_Agent."""
    from evals.simu_env_planning.envs.init import make_env
    from evals.simu_env_planning.eval import init_module
    from evals.simu_env_planning.planning.utils import set_seed
    from evals.utils import make_datasets

    benchmark.configure_paths()
    os.chdir(REPO_ROOT / "jepa-wms")
    cfg_dict = benchmark.config_for("pusht", model_name)
    cfg_dict["logging"]["optional_plots"] = False
    cfg_dict["logging"]["tqdm_silent"] = True
    cfg_dict["planner"]["decode_each_iteration"] = False
    cfg_dict["folder"] = str(Path(os.environ["JEPAWM_LOGS"]) / "paired_tmp")
    cfg_dict["tag"] = "paired"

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
    cfg.action_ratio = cfg.frameskip // model.action_skip

    env = make_env(cfg)
    agent = GC_Agent(cfg, model, dset=dset, preprocessor=preprocessor)
    default_sdpa = get_default_sdpa(model)
    return cfg, dset, preprocessor, model, env, agent, default_sdpa


def prepare_pusht_episode(cfg, dset, preprocessor, env, ep: Dict[str, Any]):
    """Exact replica of PlanEvaluator.set_episode for a fixed manifest (traj_id, offset, ep_seed)."""
    from evals.simu_env_planning.planning.utils import make_td

    traj_id = int(ep["traj_id"])
    offset = int(ep["offset"])
    ep_seed = int(ep["ep_seed"])
    traj_len = int(ep["traj_len"])
    horizon_steps = int(cfg.frameskip * cfg.task_specification.goal_H)

    # Pull raw states/actions/shape directly from PushTDataset without decoding full mp4
    init_state = np.array(dset.states[traj_id, offset].numpy(), copy=True)
    actions = dset.actions[traj_id, offset : offset + horizon_steps].clone()
    env_info = {"shape": dset.shapes[traj_id]}

    env.reset(seed=ep_seed)
    env.seed(ep_seed)
    env.update_env(env_info)
    exec_actions = preprocessor.denormalize_actions(actions)
    env.set_max_steps(cfg.task_specification.goal_max_episode_steps)
    expert_obses, rollout_infos = env.rollout(ep_seed, init_state, exec_actions, env_info)
    expert_tds = [make_td(o, info) for o, info in zip(expert_obses, rollout_infos)]
    state_g = np.array(rollout_infos[-1]["state"], copy=True)

    init_obs = expert_tds[0]
    goal_obs = expert_tds[-1]
    if goal_obs["visual"].shape[0] > 1:
        goal_obs = goal_obs.clone()
        goal_obs["visual"] = goal_obs["visual"][-1:]
    return {
        "ep_seed": ep_seed,
        "init_state": init_state,
        "env_info": env_info,
        "state_g": state_g,
        "init_obs": init_obs,
        "goal_obs": goal_obs,
    }


def replay_pusht_action(cfg, preprocessor, env, ep_bundle: Dict[str, Any], action_tensor: torch.Tensor) -> Dict[str, Any]:
    """Replay planned action [H, frameskip*action_dim] in Push-T and compute exact success & errors."""
    ep_seed = ep_bundle["ep_seed"]
    init_state = ep_bundle["init_state"]
    env_info = ep_bundle["env_info"]
    state_g = ep_bundle["state_g"]

    env.update_env(env_info)
    env.prepare(ep_seed, init_state, env_info=env_info)
    env.set_max_steps(cfg.task_specification.max_episode_steps)

    act_exec = rearrange(action_tensor.detach().cpu(), "t (f d) -> (t f) d", d=env.action_dim)
    if preprocessor is not None:
        act_exec = preprocessor.denormalize_actions(act_exec)
    obses, rewards, dones, infos = env.step_multiple(act_exec)
    cur_state = np.array(infos[-1]["state"], copy=True)
    eval_res = env.eval_state(state_g, cur_state)
    pos_diff = float(np.linalg.norm(state_g[:4] - cur_state[:4]))
    angle_diff = float(np.abs(state_g[4] - cur_state[4]))
    angle_diff = float(min(angle_diff, 2.0 * np.pi - angle_diff))
    return {
        "success": bool(eval_res["success"]),
        "pos_diff": pos_diff,
        "angle_diff_deg": float(np.degrees(angle_diff)),
        "state_dist": float(eval_res["state_dist"]),
        "ep_reward": float(sum(rewards)),
    }


def resolve_spec(spec: Dict[str, Any]) -> Dict[str, Any]:
    out = dict(spec)
    while "preset" in out:
        pname = out.pop("preset")
        base = dict(ALL_PRESETS[pname])
        base.update(out)
        out = base
    return out



def _get_fast_unroll_for_model(model, spec: Dict[str, Any]):
    pred_type = getattr(getattr(model, "model", None), "pred_type", "dino_wm")
    if pred_type == "AdaLN":
        return get_or_create_fast_adaln_unroll(
            model,
            compile_mode=spec.get("compile_mode", "default"),
            head_align=int(spec.get("head_align", 8)),
            use_kv_cache_h1=bool(spec.get("use_kv_cache_h1", True)),
            dtype_tag=str(spec.get("dtype", "bf16")),
        )
    return get_or_create_fast_unroll(
        model,
        compile_mode=spec.get("compile_mode", "default"),
        align_to=int(spec.get("align_to", 16)),
        use_kv_cache_h1=bool(spec.get("use_kv_cache_h1", True)),
        dtype_tag=str(spec.get("dtype", "bf16")),
    )


def install_planner(cfg, agent, model, spec: Dict[str, Any], default_sdpa: Any):
    """Install a fresh planner so instance-level interventions never leak across arms."""
    spec = resolve_spec(spec)
    use_sdpa = spec.get("use_sdpa", default_sdpa)
    set_predictor_sdpa(model, use_sdpa)
    if spec.get("planner_type") == "native_icem":
        agent.planner = agent.make_icem_planner(spec["icem_config"], spec.get("eval_chunk_size"))
        return agent.planner
    if spec.get("planner_type") == "icem":
        agent.planner = CEMPlanner(
            unroll=model.unroll, action_dim=model.action_dim, decode_unroll=model.decode_unroll,
            local_generator=agent.local_gpu_generator, **cfg.planner,
        )
        return agent.planner

    fast_unroll = None
    fp8_unroll = None
    unroll_fn = model.unroll
    if spec.get("fast_pred", False):
        if spec.get("fp8_cem", False) or spec.get("restart_fp8_cem", False):
            fp8_unroll = get_or_create_fast_fp8_unroll(
                model,
                compile_mode=spec.get("compile_mode", "default"),
                align_to=int(spec.get("align_to", 16)),
                use_kv_cache_h1=bool(spec.get("use_kv_cache_h1", True)),
                calib_headroom=float(spec.get("fp8_headroom", 1.2)),
            )
        if (spec.get("planner_type") == "hybrid") or (not spec.get("fp8_cem", False)):
            fast_unroll = _get_fast_unroll_for_model(model, spec)

    if spec.get("planner_type") == "hybrid":
        planner = HybridCEMAdamPlanner(
            unroll=unroll_fn,
            action_dim=model.action_dim,
            action_masks=None,
            local_generator=agent.local_gpu_generator,
            decode_unroll=model.decode_unroll,
            exp_cfg=spec,
            wm_model=model,
            fast_unroll=fast_unroll,
            cem_unroll=fp8_unroll if (fp8_unroll is not None and spec.get("fp8_cem", False)) else fast_unroll,
            restart_cem_unroll=fp8_unroll if (fp8_unroll is not None and (spec.get("restart_fp8_cem", False) or spec.get("fp8_cem", False))) else fast_unroll,
            **cfg.planner,
        )
    else:
        planner = AdaptiveCEMPlanner(
            unroll=unroll_fn,
            action_dim=model.action_dim,
            action_masks=None,
            local_generator=agent.local_gpu_generator,
            decode_unroll=model.decode_unroll,
            exp_cfg=spec,
            wm_model=model,
            **cfg.planner,
        )
        cem_runner = fp8_unroll if fp8_unroll is not None else fast_unroll
        if cem_runner is not None:
            def _fast_unroll_wrapper(z, act_suffix=None, debug=False, _p=planner, _fu=cem_runner, _diag=bool(spec.get("diagnostic", False))):
                use_final = (not _diag) and (not getattr(_p.objective, "sum_all_diffs", False))
                return _fu.unroll(z, act_suffix=act_suffix, return_final_only=use_final, debug=debug)
            planner.unroll = _fast_unroll_wrapper
    agent.planner = planner
    return planner


def run_single_act_timed(cfg, agent, model, ep_bundle: Dict[str, Any], ep: Dict[str, Any], spec: Dict[str, Any], default_sdpa: Any):
    """Set goal outside timing, synchronize CUDA around GC_Agent.act, return action + timing + meta."""
    spec = resolve_spec(spec)
    dtype_name = spec.get("dtype", "fp32")
    planner = install_planner(cfg, agent, model, spec, default_sdpa)
    icem = spec.get("planner_type") == "icem"
    if not icem:
        planner.reset_episode_state()

    goal_prepared = prepare_obs(cfg.task_specification.obs, ep_bundle["goal_obs"])
    obs_prepared = prepare_obs(cfg.task_specification.obs, ep_bundle["init_obs"])

    # Always encode goal in FP32 so paired arms evaluate against an identical target_enc
    with torch.no_grad():
        agent.set_goal(goal_prepared)

    # Reset GPU RNG to deterministic episode planning stream
    agent.local_gpu_generator.manual_seed(int(ep["plan_seed"]))
    steps_left = int(cfg.planner.horizon)

    torch.cuda.reset_peak_memory_stats()
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    if icem:
        with torch.inference_mode():
            if spec["method"] == "spectrum":
                act, counts, audit = configure_search(agent, "spectrum", ep["ep_id"], 30)
            else:
                act, counts, audit = configure_icem(agent, spec["method"], ep["ep_id"], 16, 0)
            action = act(obs_prepared, steps_left=steps_left)
    else:
        with torch.no_grad(), autocast_ctx(dtype_name):
            action = agent.act(obs_prepared, steps_left=steps_left)
    torch.cuda.synchronize()
    act_time_s = time.perf_counter() - t0
    if icem:
        rounds, steps = counts()
        details = audit() or {}
        # Main's counter includes rescoring, excludes the one-mean diagnostic per round.
        # The diagnostic is timed, as in the original implementation.
        meta = dict(iters_run=rounds, cem_iters=rounds, total_candidates=steps // steps_left,
                    total_pred_steps=steps, diagnostic_steps=rounds * steps_left,
                    stop_reason=spec["method"], final_elite_mean=None, final_std_mean=None,
                    **details)
    else:
        meta = dict(planner.last_plan_meta)
    meta["peak_vram_gb"] = float(torch.cuda.max_memory_allocated() / 1e9)
    return action, act_time_s, meta


def warmup_gpu(cfg, agent, model, ep_bundle: Dict[str, Any], ep: Dict[str, Any], specs: List[Dict[str, Any]], default_sdpa: Any):
    """Warm each arm spec independently so all batch shapes, compiled kernels, and autograd graphs stabilize."""
    for idx, spec in enumerate(specs):
        warm_spec = resolve_spec(spec)
        if warm_spec.get("planner_type") == "hybrid":
            warm_spec["cem_iters"] = 2
            warm_spec["cem_iters_min"] = 2
            warm_spec["cem_iters_max"] = 2
            warm_spec["adam_steps"] = min(2, int(warm_spec.get("adam_steps", 2)))
            warm_spec["adam_early_stop"] = False
            warm_spec["restart_plateau_ratio"] = 0.0
            warm_spec["median_restart"] = False
        else:
            warm_spec["max_iters"] = min(4, int(warm_spec.get("max_iters", 4)))
            warm_spec["diagnostic"] = False
        _, wt, wm = run_single_act_timed(cfg, agent, model, ep_bundle, ep, warm_spec, default_sdpa)
        # Run a second tiny warm pass when compiled so cudagraph/autotune caches settle before timed eps
        if warm_spec.get("fast_pred", False):
            # Pre-compile secondary static batch shapes (e.g. B=96 for std_gate_two_stage or V3 fallback) outside timing
            aux_batches = []
            if warm_spec.get("sample_mode") == "std_gate_two_stage":
                aux_batches.append(int(warm_spec.get("min_samples", 96)))
            if float(warm_spec.get("adam_fallback_rel_drop", 0.0)) > 0.0:
                aux_batches.append(int(warm_spec.get("fallback_cem_n", 96)))
            if warm_spec.get("cem_post_iter_samples") is not None:
                aux_batches.append(int(warm_spec["cem_post_iter_samples"]))
            if aux_batches:
                obs_p = prepare_obs(cfg.task_specification.obs, ep_bundle["init_obs"])
                obs_in = obs_p.to(next(model.parameters()).device, non_blocking=True).unsqueeze(0)
                fu = _get_fast_unroll_for_model(model, warm_spec)
                with torch.no_grad(), autocast_ctx(warm_spec.get("dtype", "bf16")):
                    z_w = model.encode(obs_in, act=True)
                    for ab in sorted(set(aux_batches)):
                        a_aux = torch.zeros(int(cfg.planner.horizon), ab, int(model.action_dim), device=obs_in.device)
                        _ = fu.unroll(z_w, act_suffix=a_aux, return_final_only=True)
                        _ = fu.unroll(z_w, act_suffix=a_aux, return_final_only=True)
                torch.cuda.synchronize()
            if warm_spec.get("restart_fp8_cem", False):
                obs_p = prepare_obs(cfg.task_specification.obs, ep_bundle["init_obs"])
                obs_in = obs_p.to(next(model.parameters()).device, non_blocking=True).unsqueeze(0)
                fp8_u = get_or_create_fast_fp8_unroll(
                    model,
                    compile_mode=warm_spec.get("compile_mode", "default"),
                    align_to=int(warm_spec.get("align_to", 16)),
                    use_kv_cache_h1=bool(warm_spec.get("use_kv_cache_h1", True)),
                    calib_headroom=float(warm_spec.get("fp8_headroom", 1.2)),
                )
                with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.bfloat16):
                    z_w = model.encode(obs_in, act=True)
                    a_w = torch.zeros(int(cfg.planner.horizon), int(cfg.planner.num_samples), int(model.action_dim), device=obs_in.device)
                    _ = fp8_u.unroll(z_w, act_suffix=a_w, return_final_only=True)
                    _ = fp8_u.unroll(z_w, act_suffix=a_w, return_final_only=True)
                torch.cuda.synchronize()
            _, wt2, _ = run_single_act_timed(cfg, agent, model, ep_bundle, ep, warm_spec, default_sdpa)
            print(f"[WARMUP arm={idx}] compile+first={wt:.2f}s, steady_warm={wt2:.2f}s, peak_vram={wm.get('peak_vram_gb', 0):.2f}GB", flush=True)


def slice_shard(items: List[Any], shard_str: str) -> List[Any]:
    idx_s, tot_s = shard_str.split("/")
    idx, tot = int(idx_s), int(tot_s)
    assert 0 <= idx < tot
    return [x for i, x in enumerate(items) if i % tot == idx]


def clustered_bootstrap_ci(records: List[Dict[str, Any]], n_boot: int = 10000, seed: int = 0) -> Dict[str, Any]:
    """Trajectory-clustered 95% bootstrap CI on success-rate difference (new - base) in percentage points."""
    by_traj: Dict[int, List[Tuple[int, int]]] = {}
    for r in records:
        by_traj.setdefault(int(r["traj_id"]), []).append((int(r["base"]["success"]), int(r["cand"]["success"])))
    traj_ids = sorted(by_traj.keys())
    clusters = [by_traj[t] for t in traj_ids]
    n_clusters = len(clusters)

    # Precompute cluster sums and counts for fast vectorized bootstrap
    base_sums = np.array([sum(x[0] for x in c) for c in clusters], dtype=np.float64)
    cand_sums = np.array([sum(x[1] for x in c) for c in clusters], dtype=np.float64)
    counts = np.array([len(c) for c in clusters], dtype=np.float64)

    rng = np.random.default_rng(seed)
    idx = rng.integers(0, n_clusters, size=(n_boot, n_clusters))
    boot_base = base_sums[idx].sum(axis=1) / counts[idx].sum(axis=1)
    boot_cand = cand_sums[idx].sum(axis=1) / counts[idx].sum(axis=1)
    diffs_pp = (boot_cand - boot_base) * 100.0
    lo, hi = np.percentile(diffs_pp, [2.5, 97.5])

    total_n = len(records)
    base_succ = sum(int(r["base"]["success"]) for r in records)
    cand_succ = sum(int(r["cand"]["success"]) for r in records)
    diff_pp = (cand_succ - base_succ) / total_n * 100.0

    ratios = np.array([r["base"]["act_time_s"] / r["cand"]["act_time_s"] for r in records], dtype=np.float64)
    base_times = np.array([r["base"]["act_time_s"] for r in records], dtype=np.float64)
    cand_times = np.array([r["cand"]["act_time_s"] for r in records], dtype=np.float64)
    cand_iters = np.array([r["cand"]["iters_run"] for r in records], dtype=np.float64)
    cand_steps = np.array([r["cand"]["total_pred_steps"] for r in records], dtype=np.float64)
    base_steps = np.array([r["base"]["total_pred_steps"] for r in records], dtype=np.float64)

    base_vrams = [float(r["base"]["peak_vram_gb"]) for r in records if r["base"].get("peak_vram_gb") is not None]
    cand_vrams = [float(r["cand"]["peak_vram_gb"]) for r in records if r["cand"].get("peak_vram_gb") is not None]

    both_succ = [r["ep_id"] for r in records if r["base"]["success"] and r["cand"]["success"]]
    both_fail = [r["ep_id"] for r in records if (not r["base"]["success"]) and (not r["cand"]["success"])]
    lost = [r["ep_id"] for r in records if r["base"]["success"] and (not r["cand"]["success"])]
    gained = [r["ep_id"] for r in records if (not r["base"]["success"]) and r["cand"]["success"]]

    return {
        "n_episodes": total_n,
        "n_trajectories": n_clusters,
        "base_succ": base_succ,
        "base_rate_pct": base_succ / total_n * 100.0,
        "cand_succ": cand_succ,
        "cand_rate_pct": cand_succ / total_n * 100.0,
        "diff_pp": diff_pp,
        "ci95_lo_pp": float(lo),
        "ci95_hi_pp": float(hi),
        "median_speedup": float(np.median(ratios)),
        "mean_speedup": float(np.mean(ratios)),
        "p25_speedup": float(np.percentile(ratios, 25)),
        "p75_speedup": float(np.percentile(ratios, 75)),
        "base_act_p50_s": float(np.median(base_times)),
        "base_act_p95_s": float(np.percentile(base_times, 95)),
        "cand_act_p50_s": float(np.median(cand_times)),
        "cand_act_p95_s": float(np.percentile(cand_times, 95)),
        "cand_iters_mean": float(np.mean(cand_iters)),
        "cand_iters_p50": float(np.median(cand_iters)),
        "pred_step_ratio": float(np.mean(base_steps) / max(np.mean(cand_steps), 1.0)),
        "base_peak_vram_max_gb": float(max(base_vrams)) if base_vrams else None,
        "base_peak_vram_p50_gb": float(np.median(base_vrams)) if base_vrams else None,
        "cand_peak_vram_max_gb": float(max(cand_vrams)) if cand_vrams else None,
        "cand_peak_vram_p50_gb": float(np.median(cand_vrams)) if cand_vrams else None,
        "both_succ": len(both_succ),
        "both_fail": len(both_fail),
        "lost_count": len(lost),
        "gained_count": len(gained),
        "lost_ep_ids": lost,
        "gained_ep_ids": gained,
        "pass_speedup_1_5x": bool(np.median(ratios) >= 1.5),
        "pass_ci_gt_minus3pp": bool(lo > -3.0),
        "pass_all": bool((np.median(ratios) >= 1.5) and (lo > -3.0)),
    }


def cmd_verify(args):
    device = torch.device("cuda:0")
    cfg, dset, preprocessor, model, env, agent, default_sdpa = build_runtime(args.model, device)
    manifest = json.loads(Path(args.manifest).read_text())
    ep = manifest[0]
    ep_bundle = prepare_pusht_episode(cfg, dset, preprocessor, env, ep)

    # 1. Native upstream CEMPlanner vs AdaptiveCEMPlanner(baseline_30) in FP32 (use_sdpa=True for 4.7GB VRAM safety)
    goal_prepared = prepare_obs(cfg.task_specification.obs, ep_bundle["goal_obs"])
    obs_prepared = prepare_obs(cfg.task_specification.obs, ep_bundle["init_obs"])
    verify_sdpa = True if default_sdpa is not None else default_sdpa
    set_predictor_sdpa(model, verify_sdpa)
    with torch.no_grad():
        agent.set_goal(goal_prepared)
    agent.local_gpu_generator.manual_seed(int(ep["plan_seed"]))
    with torch.no_grad():
        a_native = agent.act(obs_prepared, steps_left=int(cfg.planner.horizon))

    base_spec = parse_spec("baseline_30")
    base_spec["use_sdpa"] = verify_sdpa
    a_wrap, t_wrap, meta_wrap = run_single_act_timed(cfg, agent, model, ep_bundle, ep, base_spec, default_sdpa)
    diff = float((a_native - a_wrap).abs().max().item())
    rep_native = replay_pusht_action(cfg, preprocessor, env, ep_bundle, a_native)
    print(f"[VERIFY 1] Native vs AdaptiveCEM(baseline_30) max_abs_diff = {diff:.3e} | t={t_wrap:.2f}s | succ={rep_native['success']} pos={rep_native['pos_diff']:.2f} ang={rep_native['angle_diff_deg']:.2f}deg")
    assert diff == 0.0, f"Expected bit-exact baseline match, got {diff}"

    # 2. Exercise diagnostic + adaptive + progressive horizon screening in BF16+SDPA
    diag_spec = {"preset": "diagnostic_30", "use_sdpa": True, "dtype": "bf16"}
    a_diag, t_diag, meta_diag = run_single_act_timed(cfg, agent, model, ep_bundle, ep, diag_spec, default_sdpa)
    assert len(meta_diag["diag_means"]) == 30
    assert len(meta_diag["horizon_corrs"]) == 6
    print(f"[VERIFY 2] Diagnostic(bf16+sdpa) t={t_diag:.2f}s | iters={meta_diag['iters_run']} | h_corr_keys={sorted(meta_diag['horizon_corrs'].keys())}")

    adapt_spec = {
        "max_iters": 30,
        "skip_mean_unroll": True,
        "use_sdpa": True,
        "dtype": "bf16",
        "stop_mode": "std_and_delta",
        "min_iters": 8,
        "patience": 2,
        "std_tol": 0.15,
        "mean_delta_tol": 0.15,
        "sample_mode": "std_scaled",
        "init_samples": 300,
        "min_samples": 80,
        "decay_start_iter": 4,
        "std_ref": 0.6,
        "screen_horizon": 3,
        "screen_keep": 100,
        "screen_from_iter": 2,
    }
    a_ad, t_ad, meta_ad = run_single_act_timed(cfg, agent, model, ep_bundle, ep, adapt_spec, default_sdpa)
    rep_ad = replay_pusht_action(cfg, preprocessor, env, ep_bundle, a_ad)
    print(
        f"[VERIFY 3] Adaptive(bf16+sdpa+screen) t={t_ad:.2f}s | iters={meta_ad['iters_run']} | "
        f"cands={meta_ad['total_candidates']} | pred_steps={meta_ad['total_pred_steps']} | "
        f"stop={meta_ad['stop_reason']} | succ={rep_ad['success']}"
    )


def cmd_diag(args):
    device = torch.device("cuda:0")
    cfg, dset, preprocessor, model, env, agent, default_sdpa = build_runtime(args.model, device)
    manifest = json.loads(Path(args.manifest).read_text())
    eps = slice_shard(manifest, args.shard)
    spec = {
        "preset": "diagnostic_30",
        "use_sdpa": True if args.use_sdpa == "true" else (False if args.use_sdpa == "false" else default_sdpa),
        "dtype": args.dtype,
    }
    if args.eval_chunk_size > 0:
        spec["eval_chunk_size"] = int(args.eval_chunk_size)

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    shard_tag = args.shard.replace("/", "of")
    out_path = out_dir / f"diag_shard_{shard_tag}.jsonl"

    first_bundle = prepare_pusht_episode(cfg, dset, preprocessor, env, eps[0])
    warmup_gpu(cfg, agent, model, first_bundle, eps[0], [spec], default_sdpa)

    with out_path.open("w") as f:
        for k, ep in enumerate(eps):
            ep_bundle = first_bundle if k == 0 else prepare_pusht_episode(cfg, dset, preprocessor, env, ep)
            action, act_time_s, meta = run_single_act_timed(cfg, agent, model, ep_bundle, ep, spec, default_sdpa)
            # Replay EVERY iteration 1..30 on CPU pymunk (~15ms each -> ~0.45s/ep)
            replay_by_iter = []
            for itr_idx, mean_act in enumerate(meta["diag_means"]):
                rep = replay_pusht_action(cfg, preprocessor, env, ep_bundle, torch.tensor(mean_act, dtype=torch.float32))
                rep["itr"] = itr_idx
                replay_by_iter.append(rep)
            rec = {
                "ep_id": ep["ep_id"],
                "traj_id": ep["traj_id"],
                "offset": ep["offset"],
                "ep_seed": ep["ep_seed"],
                "plan_seed": ep["plan_seed"],
                "model": args.model,
                "dtype": args.dtype,
                "use_sdpa": spec["use_sdpa"],
                "act_time_s": act_time_s,
                "iters_run": meta["iters_run"],
                "iter_records": meta["iter_records"],
                "horizon_corrs": meta["horizon_corrs"],
                "replay_by_iter": replay_by_iter,
            }
            f.write(json.dumps(rec) + "\n")
            f.flush()
            s10 = int(replay_by_iter[9]["success"])
            s15 = int(replay_by_iter[14]["success"])
            s30 = int(replay_by_iter[29]["success"])
            print(
                f"[DIAG {args.shard} {k+1:2d}/{len(eps)}] ep={ep['ep_id']:2d} traj={ep['traj_id']:2d} "
                f"t={act_time_s:5.2f}s | s@10={s10} s@15={s15} s@30={s30} | "
                f"pos@30={replay_by_iter[29]['pos_diff']:5.1f} ang@30={replay_by_iter[29]['angle_diff_deg']:4.1f}",
                flush=True,
            )


def cmd_paired(args):
    device = torch.device("cuda:0")
    cfg, dset, preprocessor, model, env, agent, default_sdpa = build_runtime(args.model, device)
    manifest = json.loads(Path(args.manifest).read_text())
    eps = slice_shard(manifest, args.shard)
    base_spec = parse_spec(args.base_spec)
    cand_spec = parse_spec(args.cand_spec)
    if args.eval_chunk_size > 0:
        base_spec.setdefault("eval_chunk_size", int(args.eval_chunk_size))
        cand_spec.setdefault("eval_chunk_size", int(args.eval_chunk_size))

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    shard_tag = args.shard.replace("/", "of")
    out_path = out_dir / f"paired_shard_{shard_tag}.jsonl"

    first_bundle = prepare_pusht_episode(cfg, dset, preprocessor, env, eps[0])
    warmup_gpu(cfg, agent, model, first_bundle, eps[0], [base_spec, cand_spec], default_sdpa)

    with out_path.open("w") as f:
        for k, ep in enumerate(eps):
            ep_bundle = first_bundle if k == 0 else prepare_pusht_episode(cfg, dset, preprocessor, env, ep)
            # Alternate order on even/odd episodes to eliminate thermal/order drift
            order = ("base", "cand") if (ep["ep_id"] % 2 == 0) else ("cand", "base")
            out_pair = {}
            for tag in order:
                sp = base_spec if tag == "base" else cand_spec
                action, act_time_s, meta = run_single_act_timed(cfg, agent, model, ep_bundle, ep, sp, default_sdpa)
                rep = replay_pusht_action(cfg, preprocessor, env, ep_bundle, action)
                out_pair[tag] = {
                    "act_time_s": act_time_s,
                    "iters_run": meta["iters_run"],
                    "total_candidates": meta["total_candidates"],
                    "total_pred_steps": meta["total_pred_steps"],
                    "stop_reason": meta["stop_reason"],
                    "final_elite_mean": meta["final_elite_mean"],
                    "final_min_cost": meta.get("final_min_cost"),
                    "cem_best_cost": meta.get("cem_best_cost"),
                    "cem_iters": meta.get("cem_iters"),
                    "adam_steps_run": meta.get("adam_steps_run"),
                    "did_restart": meta.get("did_restart"),
                    "restart_improved": meta.get("restart_improved"),
                    "cem_time_s": meta.get("cem_time_s"),
                    "adam_time_s": meta.get("adam_time_s"),
                    "peak_vram_gb": meta.get("peak_vram_gb"),
                    "final_std_mean": meta["final_std_mean"],
                    **rep,
                }
            rec = {
                "ep_id": ep["ep_id"],
                "traj_id": ep["traj_id"],
                "offset": ep["offset"],
                "ep_seed": ep["ep_seed"],
                "plan_seed": ep["plan_seed"],
                "order": list(order),
                "model": args.model,
                "base_spec": base_spec,
                "cand_spec": cand_spec,
                "base": out_pair["base"],
                "cand": out_pair["cand"],
            }
            f.write(json.dumps(rec) + "\n")
            f.flush()
            sp_ratio = out_pair["base"]["act_time_s"] / out_pair["cand"]["act_time_s"]
            print(
                f"[PAIR {args.shard} {k+1:2d}/{len(eps)}] ep={ep['ep_id']:2d} traj={ep['traj_id']:2d} | "
                f"base={out_pair['base']['act_time_s']:5.2f}s(s={int(out_pair['base']['success'])}) vs "
                f"cand={out_pair['cand']['act_time_s']:5.2f}s(s={int(out_pair['cand']['success'])}, "
                f"it={out_pair['cand']['iters_run']:2d}, cands={out_pair['cand']['total_candidates']:4d}) | "
                f"speedup={sp_ratio:.2f}x",
                flush=True,
            )


def cmd_report(args):
    out_dir = Path(args.out_dir)
    files = sorted(out_dir.glob("paired_shard_*.jsonl"))
    if not files:
        raise SystemExit(f"No paired_shard_*.jsonl in {out_dir}")
    records = []
    seen = set()
    for p in files:
        for line in p.read_text().splitlines():
            if not line.strip():
                continue
            r = json.loads(line)
            assert r["ep_id"] not in seen, f"Duplicate ep_id {r['ep_id']}"
            seen.add(r["ep_id"])
            records.append(r)
    records.sort(key=lambda r: r["ep_id"])
    if args.expected_n and len(records) != args.expected_n:
        raise SystemExit(f"Expected {args.expected_n} episodes, found {len(records)}")
    summary = clustered_bootstrap_ci(records)
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary, indent=2))


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--mode", choices=["verify", "diag", "paired", "report"], required=True)
    p.add_argument("--model", choices=["dino-wm", "jepa-wm"], default="dino-wm")
    p.add_argument("--manifest", default="")
    p.add_argument("--out_dir", default="")
    p.add_argument("--shard", default="0/1")
    p.add_argument("--dtype", choices=["fp32", "bf16", "fp16"], default="bf16")
    p.add_argument("--use_sdpa", choices=["default", "true", "false"], default="default")
    p.add_argument("--base_spec", default="baseline_30")
    p.add_argument("--cand_spec", default="fixed_15")
    p.add_argument("--expected_n", type=int, default=0)
    p.add_argument("--eval_chunk_size", type=int, default=0)
    args = p.parse_args()

    if args.mode == "verify":
        cmd_verify(args)
    elif args.mode == "diag":
        cmd_diag(args)
    elif args.mode == "paired":
        cmd_paired(args)
    elif args.mode == "report":
        cmd_report(args)


if __name__ == "__main__":
    main()
