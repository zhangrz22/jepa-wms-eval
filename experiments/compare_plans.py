"""Interleaved Push-T and MetaWorld replay. Rotate order within each shard."""
import argparse
import hashlib
import itertools
import json
import os
from pathlib import Path

import numpy as np
import torch
import yaml

if __package__:
    from . import paired_eval as ev
    from .main_method import MW_TASKS, resolve_arms
else:
    import paired_eval as ev
    from main_method import MW_TASKS, resolve_arms


def specs_for(cfg, model):
    base = ev.parse_spec('{"preset":"baseline_30","dtype":"bf16","use_sdpa":true}')
    if model == "jepa-wm":
        base["eval_chunk_size"] = 150
    old = ev.parse_spec("fp16_v31_K8_S10_restart")
    iid = dict(old, cem_samples=96)
    held = dict(iid, cem_action_repeat=int(cfg.action_ratio))
    elite = dict(old, handoff_elite_ratio=old["restart_plateau_ratio"])
    thin = dict(old, cem_samples=150, cem_elites=10)
    half = dict(thin, cem_elites=5)
    corr10 = dict(thin, cem_correlated_block=int(cfg.action_ratio))
    corr5 = dict(half, cem_correlated_block=int(cfg.action_ratio))
    seed3 = dict(elite, handoff_elite_rank=3)
    center3 = dict(seed3, handoff_require_mean=True)
    quick3 = dict(center3, handoff_elite_min=2)
    probe = dict(corr5, restart_plateau_ratio=0.0, retry_v31=True)
    relative = dict(probe, retry_ratio=old["restart_plateau_ratio"])
    guarded = dict(probe, retry_cost_limit=0.10)
    rescue = dict(quick3, before_restart=dict(corr5, restart_plateau_ratio=0.0))
    specs = dict(base=base, v31=old, iid96=iid, held96=held, elite=elite,
                thin=thin, half=half, corr10=corr10, corr5=corr5,
                seed3=seed3, center3=center3, quick3=quick3, relative=relative, guarded=guarded,
                rescue=rescue)
    if model == "dino-wm":
        for method in ("fixed16", "reuse12", "spectrum"):
            specs[method] = dict(planner_type="icem", method=method, dtype="fp32")
    # Keep the older Push-T intervention tags and their archived specs intact.
    config = yaml.safe_load((ev.REPO_ROOT / "research/icem/planner.yaml").read_text())
    specs["icem_ref"] = dict(planner_type="native_icem", icem_config=config, dtype="bf16", use_sdpa=True)
    if model == "jepa-wm":
        specs["icem_ref"]["eval_chunk_size"] = base["eval_chunk_size"]
    specs["quick150"] = dict(quick3, cem_samples=150, cem_elites=5)
    for width, control in ((150, "quick150"), (300, "quick3")):
        specs[f"spectral{width}"] = dict(specs[control], cem_samples=width,
                                        cem_spectral_frames=int(cfg.action_ratio))
        specs[f"spectral{width}_reuse"] = dict(specs[f"spectral{width}"],
                                             cem_reuse_fraction=config["fraction_elites_reused"])
    full = specs["spectral150"]
    specs["spectral96"] = dict(full, cem_samples=96, cem_elites=3)
    specs["no_gate"] = dict(full, handoff_elite_ratio=None)
    single = specs["no_restart"] = dict(full, restart_plateau_ratio=0.0)
    # Keep restarts off in both controls so skipping the perturbation draws
    # cannot change a subsequent search. Compare no_adam -> adam_only -> no_restart.
    refined = specs["adam_only"] = dict(single, smooth_check_sigma=0.0, smooth_check_k=0)
    specs["no_adam"] = dict(refined, adam_k=0, adam_steps=0)
    wide = specs["spectral300"]
    # Keep one full target and use its geometric midpoint with 1 as the relaxed target.
    target = wide["restart_plateau_ratio"]
    early = specs["adaptive_handoff"] = dict(wide, handoff_elite_ratio=target ** .5,
                                           handoff_best_ratio=target)
    plateau = dict(adam_early_stop=True, adam_min_steps=4, adam_rel_tol=.01,
                   adam_patience=2, adam_target_ratio=target)
    specs["adaptive_refine"] = dict(wide, **plateau)
    specs["adaptive_both"] = dict(early, **plateau)
    specs["selective_restart"] = dict(wide, restart_plateau_ratio=target ** .5)
    for arm in ("no_restart", "adam_only", "no_adam", "no_gate"):
        specs["wide_" + arm] = dict(specs[arm], cem_samples=300, cem_elites=10)
    specs["taper"] = dict(wide, cem_post_iter_start=2, cem_post_iter_samples=150)
    specs["taper5"] = dict(specs["taper"], cem_post_iter_elites=5)
    specs["taper5_reuse"] = dict(specs["taper5"], cem_reuse_fraction=config["fraction_elites_reused"])
    for scale in (1, 1024):
        specs[f"grad{scale}"] = dict(wide, adam_loss_scale=scale, record_gradient=True)
    return specs


def progress_controls(reference):
    """Use the same record tests with the original width, horizon and retry allowance."""
    refine = dict(reference, adam_record_patience=3)
    progress = dict(refine, cem_record_patience=2, median_restart=bool(reference["restart_plateau_ratio"]),
                    restart_plateau_ratio=0., handoff_elite_ratio=None, handoff_std=None, handoff_rel_imp=None)
    return dict(record_refine=refine, progress=progress, remaining_refine=dict(reference, adam_remaining=True))


def reach_controls(specs):
    spectral = dict(specs["no_restart"], damp_reach=True)
    guided = dict(spectral, goal_feedback=True)
    return dict(damp_spectral=spectral, damp_iid=dict(specs["quick150"], damp_reach=True),
                guide_spectral=guided, guide_reuse=dict(guided, cem_reuse_fraction=specs["spectral150_reuse"]["cem_reuse_fraction"]))


def manifest_name(split):
    return (split if split in MW_TASKS else f"pusht_{split}") + ".json"


def search_budget(spec, meta):
    """CEM queries in one run, counting a fresh restart at full width."""
    rounds = meta["cem_iters"] - meta.get("retry_cem_iters", 0)
    expected = spec["cem_samples"] * rounds
    if "cem_post_iter_start" in spec:
        primary = rounds - int(meta["did_restart"]) * spec["restart_cem_iters"]
        reduced = max(primary - spec["cem_post_iter_start"], 0)
        expected -= reduced * (spec["cem_samples"] - spec["cem_post_iter_samples"])
    return expected


def check_icem_budget(cfg, spec, meta, horizon, shifted=False):
    p = cfg.planner
    counts = meta["icem_counts"]
    reuse = int(p.num_elites * spec["icem_config"]["fraction_elites_reused"])
    assert len(counts) == p.iterations == meta["cem_iters"]
    assert counts[0] == p.num_samples + (reuse if shifted else 0)
    assert meta["cached_candidates"] == reuse * (p.iterations - 1)
    assert meta["total_candidates"] == sum(counts)
    assert meta["total_pred_steps"] == sum(counts) * horizon


def evaluate(cfg, agent, model, bundle, ep, spec, sdpa, prep, env):
    action, latency, meta = ev.run_single_act_timed(cfg, agent, model, bundle, ep, spec, sdpa)
    if spec.get("planner_type") == "native_icem":
        check_icem_budget(cfg, spec, meta, cfg.planner.horizon)
    elif spec.get("method") == "spectrum":
        assert meta["cem_iters"] == 30 and meta["total_candidates"] == 4200
        assert meta["total_pred_steps"] == 4200 * cfg.planner.horizon
    elif spec.get("planner_type") == "icem":
        assert meta["cem_iters"] == 16 and len(meta["orders"]) == 16
        assert all(len(set(order)) == 10 for order in meta["orders"])
        extra = 0
        if spec["method"] == "reuse12":
            assert meta["widths"] == [14] + [12] * 15
            extra = sum(meta["widths"])
        assert meta["total_candidates"] == 3069 + extra
        assert meta["total_pred_steps"] == (3069 + extra) * cfg.planner.horizon
    if "cem_spectral_frames" in spec:
        assert meta["spectral_steps"] == 30
    if "cem_action_repeat" in spec:
        repeat = spec["cem_action_repeat"]
        assert repeat > 1 and meta["cem_action_repeat"] == repeat
    if "cem_samples" in spec:
        assert spec.get("cem_elites", cfg.planner.num_elites) == meta["cem_elites"]
        assert spec.get("cem_correlated_block", 1) == meta["cem_correlated_block"]
        retry_iters = meta.get("retry_cem_iters", 0)
        expected = search_budget(spec, meta)
        expected += cfg.planner.num_samples * retry_iters
        passes = 1 + int(meta["did_restart"]) + int(meta.get("did_retry", False))
        expected += passes * (spec["adam_k"] + spec["smooth_check_k"])
        expected += spec["adam_k"] * meta["adam_steps_run"]
        assert meta["total_candidates"] == expected
        assert meta["total_pred_steps"] == expected * cfg.planner.horizon
        if spec.get("retry_v31"):
            assert meta["did_retry"] == (meta["proposal_cost"] > meta["retry_threshold"])
            assert meta["final_min_cost"] == min(meta["proposal_cost"], meta.get("retry_cost", float("inf")))
    if "before_restart" in spec:
        extra = meta["correlated_cem_iters"]
        passes = 1 + int(meta["did_restart"]) + int(meta["tried_correlated"])
        expected = cfg.planner.num_samples * (meta["cem_iters"] - extra)
        expected += spec["before_restart"]["cem_samples"] * extra
        expected += passes * (spec["adam_k"] * (spec["adam_steps"] + 1) + spec["smooth_check_k"])
        assert meta["total_candidates"] == expected
        assert meta["total_pred_steps"] == expected * cfg.planner.horizon
        assert meta["adam_steps_run"] == passes * spec["adam_steps"]
        if meta["tried_correlated"]:
            assert meta["final_min_cost"] <= meta["correlated_cost"]
        else:
            assert not meta["did_restart"]
    assert torch.isfinite(action).all()
    result = ev.replay_pusht_action(cfg, prep, env, bundle, action)
    raw = action.detach().contiguous().cpu().numpy().tobytes()
    return dict(**result, **meta, act_time_s=latency, action_sha256=hashlib.sha256(raw).hexdigest())


def checked_prefix(path, episodes, provenance, orders, rank):
    """Keep the original order schedule and reject mismatched or partial rows."""
    lines = path.read_text().splitlines(keepends=True)
    if len(lines) > len(episodes):
        raise ValueError(f"{path}: extra records")
    for i, line in enumerate(lines):
        row = json.loads(line)
        expected = {**episodes[i], **provenance}
        order = list(orders[(i + rank) % len(orders)])
        if (not line.endswith("\n") or row["order"] != order or list(row["results"]) != order
                or any(row[k] != v for k, v in expected.items())):
            raise ValueError(f"{path}: incompatible row {i}")
    return lines


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", default="dino-wm", choices=["dino-wm", "jepa-wm"])
    parser.add_argument("--split", choices=["dev21", "val96_seed1_r8", "val96_seed2_r8", "main96", "train185", "fresh84", "cut42", *MW_TASKS],
                        default="dev21")
    parser.add_argument("--shard", default="0/1")
    parser.add_argument("--arms", nargs="+", default=["base", "v31", "elite"],
                        help="main selects the current strong reference. Other arms include base, icem_ref, "
                             "record_refine, progress, remaining_refine, adaptive_handoff, adaptive_refine, "
                             "adaptive_both, selective_restart, repeat, cut9, calibrated, guarded5 (Push-T with gates.json), "
                             "spectral300, spectral150, spectral300_reuse, "
                             "spectral150_reuse and the Push-T controls fixed16, reuse12, spectrum")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--exclusive", action="store_true", help="Stop if a different compute job joins the selected GPU")
    parser.add_argument("--resume-from", type=Path, help="Copy verified prefix from another directory")
    parser.add_argument("--check-first", type=int, help="Require early handoff on this dev episode before continuing")
    args = parser.parse_args()
    args.arms = resolve_arms(args.arms, args.model, args.split)
    if len(set(args.arms)) != len(args.arms):
        parser.error("--arms must be distinct after resolving main")
    if args.exclusive:
        from pusht_gpu_utils import probe
        uuid = os.environ["CUDA_VISIBLE_DEVICES"]
        card = next((g for g in probe()["gpus"] if g["uuid"] == uuid and g["idle"]), None)
        if card is None:
            raise RuntimeError("Expected one idle GPU selected by UUID")
        if args.split in MW_TASKS:
            os.environ["MUJOCO_EGL_DEVICE_ID"] = str(card["index"])

        def verify_exclusive():
            if any(r[0] == uuid and r[1] != str(os.getpid()) for r in probe()["compute_processes"]):
                raise RuntimeError("Another process joined the GPU. Discarding the current pair.")
    resume = args.resume_from.resolve() if args.resume_from else None
    out = args.out.resolve()
    out.mkdir(parents=True, exist_ok=True)
    tag = args.shard.replace("/", "of")
    manifest = Path(os.environ["JEPAWM_LOGS"]) / "manifests" / manifest_name(args.split)
    episodes = ev.slice_shard(json.loads(manifest.read_text()), args.shard)
    if args.check_first is not None:
        assert args.split == "dev21" and "elite" in args.arms
        episodes.sort(key=lambda e: e["ep_id"] != args.check_first)
        assert episodes[0]["ep_id"] == args.check_first
    task = MW_TASKS.get(args.split)
    if task:
        import paired_eval_mw as mw
        assert json.loads(manifest.read_text()) == mw.build_mw_manifest(task, 48, 1, 8, 6)
        cfg, dset, prep, model, env, expert, agent, sdpa = mw.build_runtime(task, args.model, torch.device("cuda:0"))
    else:
        cfg, dset, prep, model, env, agent, sdpa = ev.build_runtime(args.model, torch.device("cuda:0"))
    if args.split == "train185":
        from manifests import train_dataset, train185_manifest
        train = train_dataset(prep)
        if json.loads(manifest.read_text()) != train185_manifest(train, dset):
            raise ValueError("train185 must match the frozen stress test")
        dset = train
    if args.split in ("fresh84", "cut42"):
        from branch_replay import fresh_windows
        if json.loads(manifest.read_text()) != fresh_windows(manifest.parent, args.split):
            raise ValueError(f"{args.split} must match its frozen sample of unused offsets")
    if args.split == "main96":
        from manifests import main96_manifest
        if json.loads(manifest.read_text()) != main96_manifest(dset):
            raise ValueError("main96 must match the archived main validation tasks")
    specs = specs_for(cfg, args.model)
    if task:
        specs["base"] = dict(mw.parse_spec("baseline_15"), dtype="bf16", use_sdpa=True)
        if args.model == "jepa-wm":
            specs["base"]["eval_chunk_size"] = 100
            specs["icem_ref"]["eval_chunk_size"] = 100
        specs["warm"] = mw.parse_spec("mw_fp16_hybrid_warm_K8_S8")
        specs.update(reach_controls(specs))
    reference = resolve_arms(["main"], args.model, args.split)[0]
    specs.update(progress_controls(specs[reference]))
    if {"repeat", "cut9"}.intersection(args.arms):
        if task or specs[reference]["adam_steps"] != 10:
            parser.error("The fixed nine-update control needs a ten-update Push-T reference")
        specs["repeat"] = dict(specs[reference])
        specs["cut9"] = dict(specs[reference], adam_cut=9)
    if {"calibrated", "guarded5"}.intersection(args.arms):
        if task:
            parser.error("The calibrated restart requires a Push-T reference with retries")
        fitted = json.loads((manifest.parent.parent / "gates.json").read_text())
        gate = fitted["rankers"][fitted["chosen"]]["gate"]
        specs["calibrated"] = dict(specs[reference], restart_gate=gate)
        if "guarded5" in args.arms:
            specs["guarded5"] = dict(specs[reference], midpoint_limit=fitted["midpoint"]["limit"])
    specs = {tag: specs[tag] for tag in args.arms}
    if task and any(spec.get("planner_type") == "icem" for spec in specs.values()):
        parser.error("The original iCEM interventions assume 2D Push-T actions")
    names = tuple(specs)
    orders = (list(itertools.permutations(names)) if len(names) <= 3 else
              [names[i:] + names[:i] for i in range(len(names))])
    provenance = dict(model=args.model, specs=specs, torch=torch.__version__, gpu=torch.cuda.get_device_name(),
                      split=args.split, shard=args.shard, manifest_sha256=hashlib.sha256(manifest.read_bytes()).hexdigest())
    rank = int(args.shard.split("/")[0])
    filename = f"plans_{tag}.jsonl"
    prefix = checked_prefix(resume / filename, episodes, provenance, orders, rank) if resume else []
    print(f"Verified {len(prefix)} rows, {len(episodes)-len(prefix)} remaining", flush=True)
    def prepare(ep):
        if task:
            return mw.prepare_mw_episode(cfg, env, expert, agent, ep)
        return ev.prepare_pusht_episode(cfg, dset, prep, env, ep)

    first = prepare(episodes[0])
    warm = list(specs.values())
    warm.extend(s["before_restart"] for s in specs.values() if "before_restart" in s)
    if args.exclusive:
        verify_exclusive()
    if task:
        mw.warmup_gpu(cfg, agent, model, env, first, episodes[0], warm, sdpa)
    else:
        ev.warmup_gpu(cfg, agent, model, first, episodes[0], warm, sdpa)
    with (out / filename).open("x") as f:
        f.writelines(prefix)
        f.flush()
        for i, ep in enumerate(episodes[len(prefix):], start=len(prefix)):
            bundle = prepare(ep) if i else first
            order = orders[(i + rank) % len(orders)]
            results = {}
            initial = None
            if args.exclusive:
                verify_exclusive()
            for name in order:
                if task:
                    result, state = mw.run_mw_episode_arm(cfg, agent, model, prep, env, bundle, ep, specs[name], sdpa)
                    if initial is None:
                        initial = state
                    np.testing.assert_array_equal(initial, state)
                    assert [x["plan_length"] for x in result["replans"]] == [6, 6, 6, 6, 6, 5, 2]
                    for step in result["replans"]:
                        if name == "base":
                            assert step["total_candidates"] == 15 * 300
                        elif name == "icem_ref":
                            check_icem_budget(cfg, specs[name], step, step["plan_length"], step["replan_idx"] > 0)
                        elif "cem_spectral_frames" in specs[name]:
                            assert step["spectral_steps"] == step["plan_length"] * cfg.action_ratio
                            n = search_budget(specs[name], step) + specs[name]["adam_k"] * step["adam_steps_run"]
                            n += (specs[name]["adam_k"] + specs[name]["smooth_check_k"]) * (1 + step["did_restart"])
                            assert step["total_candidates"] == n and step["total_pred_steps"] == n * step["plan_length"]
                    results[name] = dict(result, act_time_s=result["total_act_time_s"])
                else:
                    results[name] = evaluate(cfg, agent, model, bundle, ep, specs[name], sdpa, prep, env)
                if args.exclusive:
                    verify_exclusive()
            if i == 0 and args.check_first is not None:
                print("First episode", ep["ep_id"], results["elite"], flush=True)
                assert results["elite"]["elite_handoff"]
            row = {**ep, **provenance, "order": order, "results": results}
            if task:
                row.update(init_state_sha256=hashlib.sha256(initial.tobytes()).hexdigest(),
                           expert_success=bundle["expert_success"], expert_reward=float(bundle["expert_reward"]))
            for key in (("goal_obs",) if task else ("init_obs", "goal_obs")):
                image = bundle[key]["visual"]
                row[key + "_sha256"] = hashlib.sha256(image.cpu().contiguous().numpy().tobytes()).hexdigest()
            print(json.dumps(row, allow_nan=False), file=f, flush=True)
            print(ep["ep_id"], *[(k, int(v["success"]), round(v["act_time_s"], 3),
                                  v["total_candidates"]) for k, v in results.items()], flush=True)


if __name__ == "__main__":
    main()
