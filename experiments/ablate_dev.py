"""Multi-variant strictly paired ablation runner on dev21 (rotates execution order per episode)."""
import argparse
import json
import sys
from pathlib import Path
from typing import Any, Dict, List

import numpy as np
import torch

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))
sys.path.insert(0, str(REPO_ROOT / "jepa-wms"))
sys.path.insert(0, str(REPO_ROOT / "jepa-wms/scripts"))

from experiments.paired_eval import (
    build_runtime,
    clustered_bootstrap_ci,
    prepare_pusht_episode,
    replay_pusht_action,
    run_single_act_timed,
    warmup_gpu,
)


def default_variants(dtype: str, use_sdpa: Any) -> Dict[str, Dict[str, Any]]:
    common = {"dtype": dtype, "use_sdpa": use_sdpa}
    return {
        "baseline_30": {**common, "preset": "baseline_30"},
        "fixed_15": {**common, "preset": "fixed_15"},
        "es_std030_p2": {
            **common,
            "max_iters": 30, "skip_mean_unroll": True,
            "stop_mode": "std_only", "std_tol": 0.30, "min_iters": 8, "patience": 2,
            "sample_mode": "const",
        },
        "es_std035_p2": {
            **common,
            "max_iters": 30, "skip_mean_unroll": True,
            "stop_mode": "std_only", "std_tol": 0.35, "min_iters": 8, "patience": 2,
            "sample_mode": "const",
        },
        "dyn_std_n80": {
            **common,
            "max_iters": 30, "skip_mean_unroll": True,
            "stop_mode": "none",
            "sample_mode": "std_scaled", "init_samples": 300, "min_samples": 80,
            "decay_start_iter": 2, "std_ref": 0.85, "std_power": 1.0,
        },
        "es_dyn_n80": {
            **common,
            "max_iters": 30, "skip_mean_unroll": True,
            "stop_mode": "std_only", "std_tol": 0.30, "min_iters": 8, "patience": 2,
            "sample_mode": "std_scaled", "init_samples": 300, "min_samples": 80,
            "decay_start_iter": 2, "std_ref": 0.85, "std_power": 1.0,
        },
        "ace_const_k3": {
            **common,
            "max_iters": 30, "skip_mean_unroll": True,
            "stop_mode": "std_only", "std_tol": 0.30, "min_iters": 8, "patience": 2,
            "sample_mode": "const", "keep_elites": 3,
        },
        "ace_n80_k3": {
            **common,
            "max_iters": 30, "skip_mean_unroll": True,
            "stop_mode": "std_only", "std_tol": 0.30, "min_iters": 8, "patience": 2,
            "sample_mode": "std_scaled", "init_samples": 300, "min_samples": 80,
            "decay_start_iter": 2, "std_ref": 0.85, "std_power": 1.0,
            "keep_elites": 3,
        },
        "ace_n60_k4": {
            **common,
            "max_iters": 30, "skip_mean_unroll": True,
            "stop_mode": "std_only", "std_tol": 0.33, "min_iters": 8, "patience": 2,
            "sample_mode": "std_scaled", "init_samples": 300, "min_samples": 60,
            "decay_start_iter": 2, "std_ref": 0.85, "std_power": 1.0,
            "keep_elites": 4,
        },
        "ace_n80_k3_scr": {
            **common,
            "max_iters": 30, "skip_mean_unroll": True,
            "stop_mode": "std_only", "std_tol": 0.30, "min_iters": 8, "patience": 2,
            "sample_mode": "std_scaled", "init_samples": 300, "min_samples": 80,
            "decay_start_iter": 2, "std_ref": 0.85, "std_power": 1.0,
            "keep_elites": 3,
            "screen_horizon": 4, "screen_keep": 120, "screen_min_std": 0.80,
        },
    }


def cmd_run(args):
    device = torch.device("cuda:0")
    cfg, dset, preprocessor, model, env, agent, default_sdpa = build_runtime(args.model, device)
    use_sdpa = default_sdpa if args.use_sdpa == "default" else (args.use_sdpa == "true")

    if args.variants_json:
        variants = json.loads(Path(args.variants_json).read_text())
    else:
        variants = default_variants(args.dtype, use_sdpa)
    names = list(variants.keys())
    assert "baseline_30" in variants

    manifest = json.loads(Path(args.manifest).read_text())
    shard_idx, num_shards = [int(x) for x in args.shard.split("/")]
    all_eps = manifest if isinstance(manifest, list) else manifest["episodes"]
    eps = [ep for i, ep in enumerate(all_eps) if i % num_shards == shard_idx]

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    out_file = out_dir / f"ablate_shard_{shard_idx}of{num_shards}.jsonl"

    # Warmup GPU on first episode across all variant specs (compiles fast_pred graphs outside timing)
    if eps:
        warm_bundle = prepare_pusht_episode(cfg, dset, preprocessor, env, eps[0])
        warmup_gpu(cfg, agent, model, warm_bundle, eps[0], [variants[vn] for vn in names], default_sdpa)

        # Quick sanity check on shard 0: skip_mean_unroll must be 0.0 diff vs baseline_30
        if shard_idx == 0 and args.check_exact:
            a0, t0, m0 = run_single_act_timed(cfg, agent, model, warm_bundle, eps[0], variants["baseline_30"], default_sdpa)
            sp_skip = {**variants["baseline_30"], "skip_mean_unroll": True}
            a1, t1, m1 = run_single_act_timed(cfg, agent, model, warm_bundle, eps[0], sp_skip, default_sdpa)
            diff = float((a0 - a1).abs().max().item())
            print(
                f"[EXACT CHECK] skip_mean_unroll max_abs_diff={diff:.3e} | "
                f"t0={t0:.2f}s (steps={m0['total_pred_steps']}) vs t1={t1:.2f}s (steps={m1['total_pred_steps']})",
                flush=True,
            )
            assert diff == 0.0, f"skip_mean_unroll changed actions: {diff}"

    with out_file.open("w") as f:
        for k, ep in enumerate(eps):
            ep_bundle = prepare_pusht_episode(cfg, dset, preprocessor, env, ep)
            # Rotate order by ep_id to cancel any thermal / cache ordering bias
            shift = int(ep["ep_id"]) % len(names)
            order = names[shift:] + names[:shift]
            results = {}
            for vname in order:
                action, act_time_s, meta = run_single_act_timed(
                    cfg, agent, model, ep_bundle, ep, variants[vname], default_sdpa
                )
                rep = replay_pusht_action(cfg, preprocessor, env, ep_bundle, action)
                results[vname] = {
                    "act_time_s": act_time_s,
                    "iters_run": meta["iters_run"],
                    "total_candidates": meta["total_candidates"],
                    "total_pred_steps": meta["total_pred_steps"],
                    "stop_reason": meta["stop_reason"],
                    "final_elite_mean": meta["final_elite_mean"],
                    "final_min_cost": meta["final_min_cost"],
                    "final_std_mean": meta["final_std_mean"],
                    "peak_vram_gb": meta.get("peak_vram_gb", 0.0),
                    **rep,
                }
            rec = {
                "ep_id": ep["ep_id"],
                "traj_id": ep["traj_id"],
                "offset": ep["offset"],
                "ep_seed": ep["ep_seed"],
                "plan_seed": ep["plan_seed"],
                "order": order,
                "model": args.model,
                "results": results,
            }
            f.write(json.dumps(rec) + "\n")
            f.flush()
            bt = results["baseline_30"]["act_time_s"]
            bs = int(results["baseline_30"]["success"])
            parts = [f"base={bt:.2f}s({bs})"]
            disp_names = [vn for vn in ["fixed_15", "es_std030_p2", "es_dyn_n80", "ace_n80_k3", "ace_n60_k4", "ace_n80_k3_scr"] if vn in results]
            if not disp_names:
                disp_names = [vn for vn in names if vn != "baseline_30"]
            for vn in disp_names:
                if vn in results:
                    r = results[vn]
                    parts.append(f"{vn}={bt/r['act_time_s']:.2f}x({int(r['success'])},it={r['iters_run']})")
            print(f"[ABL {args.shard} {k+1:2d}/{len(eps)}] ep={ep['ep_id']:2d} | " + " | ".join(parts), flush=True)


def cmd_report(args):
    out_dir = Path(args.out_dir)
    files = sorted(out_dir.glob("ablate_shard_*.jsonl"))
    records = []
    seen = set()
    for p in files:
        for line in p.read_text().splitlines():
            if not line.strip():
                continue
            r = json.loads(line)
            assert r["ep_id"] not in seen
            seen.add(r["ep_id"])
            records.append(r)
    records.sort(key=lambda r: r["ep_id"])
    names = list(records[0]["results"].keys())
    if "baseline_30" in names:
        names = ["baseline_30"] + [n for n in names if n != "baseline_30"]

    print(f"\n=== ABLATION SUMMARY ({len(records)} episodes, model={records[0]['model']}) ===")
    hdr = (
        f"{'variant':16s} | {'succ':9s} | {'delta_pp':8s} | {'CI95_pp':15s} | "
        f"{'lost/gain':9s} | {'med_sp':7s} | {'p50_s':6s} | {'p95_s':6s} | {'avg_it':6s} | {'avg_cand':8s} | {'avg_step':8s}"
    )
    print(hdr)
    print("-" * len(hdr))
    summary = {}
    for vn in names:
        paired = []
        for r in records:
            paired.append(
                {
                    "ep_id": r["ep_id"],
                    "traj_id": r["traj_id"],
                    "base": r["results"]["baseline_30"],
                    "cand": r["results"][vn],
                }
            )
        st = clustered_bootstrap_ci(paired)
        summary[vn] = st
        c_list = [r["results"][vn] for r in records]
        avg_it = float(np.mean([x["iters_run"] for x in c_list]))
        avg_c = float(np.mean([x["total_candidates"] for x in c_list]))
        avg_st = float(np.mean([x["total_pred_steps"] for x in c_list]))
        ci_lo, ci_hi = (st["ci95_lo_pp"], st["ci95_hi_pp"])
        n_succ = sum(int(x["success"]) for x in c_list)
        print(
            f"{vn:16s} | {n_succ:2d}/{len(records):2d} {100*n_succ/len(records):4.1f}% | "
            f"{st['diff_pp']:+7.2f}  | [{ci_lo:+6.2f},{ci_hi:+6.2f}] | "
            f"{len(st['lost_ep_ids']):2d} / {len(st['gained_ep_ids']):2d}   | "
            f"{st['median_speedup']:6.2f}x | {st['cand_act_p50_s']:5.2f}s | {st['cand_act_p95_s']:5.2f}s | "
            f"{avg_it:6.1f} | {avg_c:8.0f} | {avg_st:8.0f}"
        )
        if st["lost_ep_ids"] or st["gained_ep_ids"]:
            print(f"    -> lost={st['lost_ep_ids']} gained={st['gained_ep_ids']}")
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2))


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--mode", choices=["run", "report"], required=True)
    p.add_argument("--model", choices=["dino-wm", "jepa-wm"], default="dino-wm")
    p.add_argument("--manifest", default="")
    p.add_argument("--out_dir", required=True)
    p.add_argument("--shard", default="0/1")
    p.add_argument("--dtype", choices=["fp32", "bf16"], default="bf16")
    p.add_argument("--use_sdpa", choices=["default", "true", "false"], default="default")
    p.add_argument("--variants_json", default="")
    p.add_argument("--check_exact", action="store_true")
    args = p.parse_args()
    if args.mode == "run":
        cmd_run(args)
    else:
        cmd_report(args)


if __name__ == "__main__":
    main()
