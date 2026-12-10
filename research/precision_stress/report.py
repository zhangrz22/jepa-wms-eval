"""Summarize full-path coverage and source-level binomial uncertainty."""
import argparse
import json
from pathlib import Path

import numpy as np
from scipy.stats import beta


def report(folder):
    manifest = json.loads(Path(__file__).with_name("tasks.json").read_text())
    sources = {}
    nested = {}
    calibration = []
    pools = []
    for task in manifest:
        row = json.loads((folder / f"{task['task_id']}.json").read_text())
        assert row["task"] == task and len(row["rounds"]) == 16
        for i, r in enumerate(row["rounds"]):
            order = r["order"]
            width = max(order.index(e) + 1 for e in r["elite"])
            val = [r["approx"][j] for j in order]
            gap = (val[14] - val[9]) / max(val[29] - val[0], 1e-8)
            if task["partition"] == "cal":
                calibration.append((width, gap))
            else:
                src = task["trajectory_id"]
                sources[src] = max(sources.get(src, 0), width)
                pools.append((i + 1, len(val), width, gap))
                # Common permutation produces nested subsets of the same visited pool.
                rng = np.random.default_rng([919, task["task_id"], i])
                perm = rng.permutation(len(order))
                for size in (32, 64, 96):
                    subset = perm[:size]
                    exact = np.array(r["exact"])[subset]
                    approx = np.array(r["approx"])[subset]
                    ranks = np.argsort(approx, kind="stable").argsort() + 1
                    needed = max(ranks[np.argsort(exact, kind="stable")[:10]])
                    nested.setdefault(size, []).append(needed)
    for k in (10, 12, 14, 20):
        n = len(sources)
        misses = sum(v > k for v in sources.values())
        upper = 1 if misses == n else beta.ppf(.95, misses + 1, n - misses)
        print(f"width={k} missed_pools={sum(p[2]>k for p in pools)}/{len(pools)} "
              f"missed_sources={misses}/{n} one_sided_95pct_upper={upper:.4f}")
    for i in range(1, 17):
        group = [p for p in pools if p[0] == i]
        print(f"round={i} pool={group[0][1]} max_width={max(p[2] for p in group)}")
    for size, needed in sorted(nested.items()):
        counts = [sum(w > k for w in needed) for k in (10, 12, 14, 20)]
        print(f"counterfactual_pool={size} misses_at_10_12_14_20={counts} pools={len(needed)}")
    failures = [gap for width, gap in calibration if width > 14]
    if failures:
        threshold = max(failures)
        alerts = [p for p in pools if p[3] <= threshold]
        print(f"calibration_threshold={threshold} alerts={len(alerts)} "
              f"detected_failures={sum(p[2]>14 for p in alerts)}")
    else:
        print("No calibration failures at width 14. Alarm uncalibrated.")


def deployment_report(folder):
    tasks = json.loads(Path(__file__).with_name("tasks.json").read_text())
    rows = []
    for t in tasks:
        if t["partition"] != "test" or t["task_id"] % 2:
            continue
        r = json.loads((folder / "deploy" / f"{t['task_id']}.json").read_text())
        diagnostic = json.loads((folder / f"{t['task_id']}.json").read_text())
        assert r["task"] == t == diagnostic["task"]
        a, b = r["fixed16"], r["top14"]
        assert a["action"] == diagnostic["action"] and a["success"] == diagnostic["success"]
        assert a["orders"] == [v["elite"] for v in diagnostic["rounds"]]
        rows.append((a, b))
    sec = np.array([[a["seconds"], b["seconds"]] for a, b in rows])
    ratios = sec[:, 0] / sec[:, 1]
    rng = np.random.default_rng(20261210)
    ci = np.quantile(np.median(rng.choice(ratios, (10000, len(rows))), axis=1), [.025, .975])
    print("seconds p50,p95 (columns full, top14)", np.quantile(sec, [.5, .95], axis=0))
    print("paired median speedup and bootstrap interval", np.median(ratios), ci)
    for key in ("orders", "action", "success"):
        print(key, "matches", sum(a[key] == b[key] for a, b in rows), "/", len(rows))
    print("wins full/top14", [sum(pair[i]["success"] for pair in rows) for i in (0, 1)])


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("folder", type=Path)
    parser.add_argument("--deploy", action="store_true")
    args = parser.parse_args()
    (deployment_report if args.deploy else report)(args.folder)
