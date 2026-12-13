"""Interleaved Push-T replay. Rotate the evaluation order within each shard."""
import argparse
import hashlib
import itertools
import json
import os
from pathlib import Path

import torch

import paired_eval as ev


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
    return dict(base=base, v31=old, iid96=iid, held96=held, elite=elite,
                thin=thin, half=half, corr10=corr10, corr5=corr5,
                seed3=seed3, center3=center3, quick3=quick3, relative=relative, guarded=guarded,
                rescue=rescue)


def evaluate(cfg, agent, model, bundle, ep, spec, sdpa, prep, env):
    action, latency, meta = ev.run_single_act_timed(cfg, agent, model, bundle, ep, spec, sdpa)
    if "cem_action_repeat" in spec:
        repeat = spec["cem_action_repeat"]
        assert repeat > 1 and meta["cem_action_repeat"] == repeat
    if "cem_samples" in spec:
        assert spec.get("cem_elites", cfg.planner.num_elites) == meta["cem_elites"]
        assert spec.get("cem_correlated_block", 1) == meta["cem_correlated_block"]
        retry_iters = meta.get("retry_cem_iters", 0)
        expected = spec["cem_samples"] * (meta["cem_iters"] - retry_iters)
        expected += cfg.planner.num_samples * retry_iters
        passes = 1 + int(meta["did_restart"]) + int(meta.get("did_retry", False))
        expected += passes * (spec["adam_k"] + spec["smooth_check_k"])
        expected += spec["adam_k"] * meta["adam_steps_run"]
        assert meta["total_candidates"] == expected
        if spec.get("retry_v31"):
            assert meta["did_retry"] == (meta["proposal_cost"] > meta["retry_threshold"])
            assert meta["final_min_cost"] == min(meta["proposal_cost"], meta.get("retry_cost", float("inf")))
            assert meta["total_pred_steps"] == expected * cfg.planner.horizon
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
    parser.add_argument("--split", choices=["dev21", "val96_seed1_r8", "val96_seed2_r8"], default="dev21")
    parser.add_argument("--shard", default="0/1")
    parser.add_argument("--arms", nargs="+", default=["base", "v31", "elite"])
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--resume-from", type=Path, help="Copy verified prefix from another directory")
    parser.add_argument("--check-first", type=int, help="Require early handoff on this dev episode before continuing")
    args = parser.parse_args()
    resume = args.resume_from.resolve() if args.resume_from else None
    out = args.out.resolve()
    out.mkdir(parents=True, exist_ok=True)
    tag = args.shard.replace("/", "of")
    manifest = Path(os.environ["JEPAWM_LOGS"]) / f"manifests/pusht_{args.split}.json"
    episodes = ev.slice_shard(json.loads(manifest.read_text()), args.shard)
    if args.check_first is not None:
        assert args.split == "dev21" and "elite" in args.arms
        episodes.sort(key=lambda e: e["ep_id"] != args.check_first)
        assert episodes[0]["ep_id"] == args.check_first
    cfg, dset, prep, model, env, agent, sdpa = ev.build_runtime(args.model, torch.device("cuda:0"))
    specs = specs_for(cfg, args.model)
    specs = {tag: specs[tag] for tag in args.arms}
    names = tuple(specs)
    orders = (list(itertools.permutations(names)) if len(names) <= 3 else
              [names[i:] + names[:i] for i in range(len(names))])
    provenance = dict(model=args.model, specs=specs, torch=torch.__version__, gpu=torch.cuda.get_device_name(),
                      split=args.split, shard=args.shard, manifest_sha256=hashlib.sha256(manifest.read_bytes()).hexdigest())
    rank = int(args.shard.split("/")[0])
    filename = f"plans_{tag}.jsonl"
    prefix = checked_prefix(resume / filename, episodes, provenance, orders, rank) if resume else []
    print(f"Verified {len(prefix)} rows, {len(episodes)-len(prefix)} remaining", flush=True)
    first = ev.prepare_pusht_episode(cfg, dset, prep, env, episodes[0])
    warm = list(specs.values())
    warm.extend(s["before_restart"] for s in specs.values() if "before_restart" in s)
    ev.warmup_gpu(cfg, agent, model, first, episodes[0], warm, sdpa)
    with (out / filename).open("x") as f:
        f.writelines(prefix)
        f.flush()
        for i, ep in enumerate(episodes[len(prefix):], start=len(prefix)):
            bundle = ev.prepare_pusht_episode(cfg, dset, prep, env, ep) if i else first
            order = orders[(i + rank) % len(orders)]
            results = {}
            for name in order:
                results[name] = evaluate(cfg, agent, model, bundle, ep, specs[name], sdpa, prep, env)
            if i == 0 and args.check_first is not None:
                print("First episode", ep["ep_id"], results["elite"], flush=True)
                assert results["elite"]["elite_handoff"]
            row = {**ep, **provenance, "order": order, "results": results}
            print(json.dumps(row, allow_nan=False), file=f, flush=True)
            print(ep["ep_id"], *[(k, int(v["success"]), round(v["act_time_s"], 3),
                                  v["total_candidates"]) for k, v in results.items()], flush=True)


if __name__ == "__main__":
    main()
