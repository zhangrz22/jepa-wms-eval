"""Recompute paired planning metrics from raw shards and check the fixed manifests."""
import argparse
import hashlib
import itertools
import json
from collections import Counter
from pathlib import Path

import numpy as np


def load_run(folder, manifest, historical):
    raw = manifest.read_bytes()
    expected = json.loads(raw)
    digest = hashlib.sha256(raw).hexdigest()
    rows = []
    for path in sorted(folder.glob("paired*.jsonl" if historical else "plans_*.jsonl")):
        shard = [json.loads(line) for line in path.read_text().splitlines()]
        if not historical:
            rank, total = map(int, path.stem.removeprefix("plans_").split("of"))
            ids = [e["ep_id"] for e in expected[rank::total]]
            if sorted(r["ep_id"] for r in shard) != sorted(ids):
                raise ValueError(f"{path}: incorrect episode assignment")
            names = tuple(shard[0]["specs"])
            orders = (list(itertools.permutations(names)) if len(names) <= 3 else
                      [names[i:] + names[:i] for i in range(len(names))])
            for i, row in enumerate(shard):
                assert row["shard"] == f"{rank}/{total}"
                assert tuple(row["order"]) == tuple(row["results"]) == orders[(i+rank) % len(orders)]
            status = folder / f"exit_{rank}"
            if status.exists():
                assert status.read_text().strip() == "0", status
        for row in shard:
            if historical:
                row["results"] = {name: row[name] for name in ("base", "cand")}
                for arm in row["results"].values():
                    if "total_act_time_s" in arm:
                        arm["act_time_s"] = arm["total_act_time_s"]
            else:
                assert row["manifest_sha256"] == digest
                assert set(row["results"]) == set(row["specs"]) == set(row["order"])
                assert len(row["order"]) == len(row["results"])
            for arm in row["results"].values():
                assert np.isfinite(arm["act_time_s"]) and arm["act_time_s"] > 0
                assert type(arm["success"]) is bool
                if "traj_id" in row:
                    assert arm["success"] == (arm["pos_diff"] < 20 and arm["angle_diff_deg"] < 20)

        rows.extend(shard)
    rows.sort(key=lambda r: r["ep_id"])
    if [r["ep_id"] for r in rows] != [e["ep_id"] for e in expected]:
        raise ValueError(f"{folder} has missing, extra or duplicate episodes")
    for row, ep in zip(rows, expected):
        for key in ("ep_seed", "plan_seed", "traj_id", "offset", "task", "seen_origin"):
            if key in ep:
                assert row[key] == ep[key], (folder, key, row["ep_id"])
        assert row["model"] == rows[0]["model"]
        if not historical:
            assert row["specs"] == rows[0]["specs"]
            assert row["gpu"] == rows[0]["gpu"] and row["torch"] == rows[0]["torch"]
    return rows


def compare(rows, ref, name):
    def field(arm, key):
        return np.array([r["results"][arm][key] for r in rows])
    a, b = field(ref, "success").astype(int), field(name, "success").astype(int)
    t0, t1 = field(ref, "act_time_s"), field(name, "act_time_s")
    groups, ix = np.unique([r.get("traj_id", r["ep_id"]) for r in rows], return_inverse=True)
    draws = np.random.default_rng(0).integers(0, len(groups), (10000, len(groups)))
    counts = np.bincount(ix)[draws].sum(1)
    def rate(x):
        return np.bincount(ix, weights=x)[draws].sum(1) / counts
    bounds = np.percentile((rate(b) - rate(a)) * 100, [2.5, 97.5])
    def ids(flag):
        return [r["ep_id"] for r, match in zip(rows, flag) if match]
    result = dict(ref=ref, arm=name, n=len(rows), clusters=len(groups), ref_success=int(a.sum()),
                  success=int(b.sum()), delta_pp=float(100 * (b-a).mean()), ci_pp=bounds.tolist(),
                  lost=ids(a>b), gained=ids(a<b), speedup=float(np.median(t0/t1)),
                  faster=int((t0>t1).sum()), ref_p50=float(np.median(t0)),
                  p50=float(np.median(t1)), p95=float(np.percentile(t1, 95)),
                  mean_candidates=float(field(name, "total_candidates").mean()),
                  pred_step_ratio=float(field(ref, "total_pred_steps").sum()/field(name, "total_pred_steps").sum()))
    if "action_sha256" in rows[0]["results"][name]:
        # Each sampled trajectory contributes every one of its episodes.
        ratios = np.sort(t0 / t1)
        repeats = np.zeros((len(draws), len(groups)), dtype=int)
        np.add.at(repeats, (np.arange(len(draws))[:, None], draws), 1)
        cum = repeats[:, ix[np.argsort(t0 / t1)]].cumsum(axis=1)
        low = (cum <= ((counts - 1) // 2)[:, None]).sum(1)
        high = (cum <= (counts // 2)[:, None]).sum(1)
        medians = (ratios[low] + ratios[high]) / 2
        result["speed_ci"] = np.percentile(medians, [2.5, 97.5]).tolist()
        result["time_saved_pct"] = float(100 * (1 - t1.sum() / t0.sum()))
        result["median_time_saved_pct"] = float(100 * np.median(1 - t1/t0))
        result["ref_peak_gb"] = float(field(ref, "peak_vram_gb").max())
        result["identical_actions"] = int((field(ref, "action_sha256")==field(name, "action_sha256")).sum())
        if "pos_diff" in rows[0]["results"][name]:
            result.update(ref_pos_p50=float(np.median(field(ref, "pos_diff"))),
                          pos_p50=float(np.median(field(name, "pos_diff"))),
                          ref_angle_p50=float(np.median(field(ref, "angle_diff_deg"))),
                          angle_p50=float(np.median(field(name, "angle_diff_deg"))))
        else:
            result.update(ref_state_p50=float(np.median(field(ref, "state_dist"))),
                          state_p50=float(np.median(field(name, "state_dist"))),
                          any_success=int(field(name, "any_step_success").sum()))
        result.update(peak_gb=float(field(name, "peak_vram_gb").max()),
                      ref_p95=float(np.percentile(t0, 95)), ref_sum_s=float(t0.sum()), sum_s=float(t1.sum()),
                      ref_candidates=int(field(ref, "total_candidates").sum()),
                      candidates=int(field(name, "total_candidates").sum()))
        if "did_restart" in rows[0]["results"][name]:
            extra = rows[0]["specs"][name]["restart_cem_iters"]
            result["restarts"] = int(field(name, "did_restart").sum())
            other = extra * field(name, "did_restart")
            if "tried_correlated" in rows[0]["results"][name]:
                other = other + field(name, "correlated_cem_iters")
                result["extra_proposals"] = int(field(name, "tried_correlated").sum())
                result["proposal_wins"] = int((field(name, "correlated_improved")
                                               & ~field(name, "restart_improved")).sum())
            if "did_retry" in rows[0]["results"][name]:
                other = field(name, "retry_cem_iters")
                retry = field(name, "did_retry")
                result.update(retries=int(retry.sum()), retry_wins=int(field(name, "retry_won").sum()),
                              direct_success=int(b[~retry].sum()), retry_success=int(b[retry].sum()))
                for tag, mask in (("direct", ~retry), ("retry", retry)):
                    if mask.any():
                        result[tag + "_p50"] = float(np.median(t1[mask]))
                        result[tag + "_sum_s"] = float(t1[mask].sum())
            result["mean_primary_iters"] = float((field(name, "cem_iters") - other).mean())
        if "elite_handoff" in rows[0]["results"][name]:
            switched = field(name, "elite_handoff")
            result["handoffs"] = ids(switched)
            if ref == "v31":
                result["ref_rounds"] = int(field(ref, "cem_iters").sum())
                result["rounds"] = int(field(name, "cem_iters").sum())
                for key, mask in (("early", switched), ("unchanged", ~switched)):
                    if mask.any():
                        result[key + "_speedup"] = float(np.median(t0[mask] / t1[mask]))
    return result


def historical_runs(root, output):
    for folder in sorted([*root.glob("stage5_val96_*"), *root.glob("stage4_ep48_*"),
                          *root.glob("sprint4*dev21*")]):
        mw = folder.name.startswith("stage4")
        if mw:
            split = "mw_reach_wall_ep48" if "reach_wall" in folder.name else "mw_reach_ep48"
        else:
            split = "pusht_dev21" if "dev21" in folder.name else "pusht_val96_seed1_r8"
        rows = load_run(folder, root / "manifests" / (split + ".json"), True)
        result = compare(rows, "base", "cand")
        if (folder / "summary.json").exists():
            stored = json.loads((folder / "summary.json").read_text())
            assert result["ref_success"] == stored["base_success" if mw else "base_succ"]
            assert result["success"] == stored["cand_success" if mw else "cand_succ"]
            assert np.isclose(result["speedup"], stored["median_speedup"])
            assert np.allclose(result["ci_pp"], [stored["ci95_lo_pp"], stored["ci95_hi_pp"]])
            for k in ("lost", "gained"):
                assert result[k] == sorted(stored[k + "_ep_ids"])
        output[folder.name] = [result]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path, help="directory with manifests/ and run subdirectories")
    parser.add_argument("--historical", action="store_true")
    parser.add_argument("--runs", nargs="*", default=[])
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    root = args.root
    output = {}
    if args.historical:
        historical_runs(root, output)
        if not output:
            raise FileNotFoundError(f"No historical runs under {root}")
    for run in args.runs:
        folder = root / run
        with next(folder.glob("plans_*.jsonl")).open() as f:
            first = json.loads(f.readline())
        split = first["split"]
        rows = load_run(folder, root / "manifests" / f"pusht_{split}.json", False)
        print(run, Counter(tuple(r["order"]) for r in rows))
        names = list(first["specs"])
        output[run] = [compare(rows, a, b) for i, a in enumerate(names) for b in names[i+1:]]
    for key, comparisons in output.items():
        for d in comparisons:
            print(key, d["ref"], d["arm"], d["ref_success"], d["success"], "/", d["n"],
                  "lost/gained", len(d["lost"]), len(d["gained"]),
                  "CI", np.round(d["ci_pp"], 2), "speed", round(d["speedup"], 3))
    args.out.write_text(json.dumps(output, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
