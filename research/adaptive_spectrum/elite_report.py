"""Paired episode-level comparisons. Negative differences favor the adaptive arm."""
import json
from pathlib import Path
import sys

import numpy as np


def report(folder):
    rows = [json.loads(line) for f in folder.glob("elite-*.log")
            for line in f.read_text().splitlines() if line.startswith('{"ep":') and line.endswith("}}")]
    rows.sort(key=lambda r: r["ep"])
    assert len({r["ep"] for r in rows}) == len(rows)
    n = len(rows)
    print("episodes", n)
    if not n:
        return
    idx = np.random.default_rng(42).integers(n, size=(10000, n))
    metrics = {}
    for arm in ("fixed", "elite", "shuffle"):
        runs = [r["arms"][arm] for r in rows]
        stats = {k: np.array([[step[k] for step in run] for run in runs])
                 for k in ("best", "top3", "dc", "seconds", "update_s")}
        d = np.array([run[-1]["replay"]["state_dist"] for run in runs])
        wins = sum(run[-1]["replay"]["success"] for run in runs)
        print(arm, wins, "distance", d.mean(), "seconds", np.median(stats["seconds"].sum(1)),
              "update ms", 1000*np.median(stats["update_s"].sum(1)))
        for k in ("best", "top3", "dc"):
            print(k, stats[k].mean(0))
        metrics[arm] = dict(best=stats["best"][:, -1], top3=stats["top3"][:, -1], distance=d)
    for ref in ("fixed", "shuffle"):
        for k, x in metrics["elite"].items():
            delta = x - metrics[ref][k]
            print(ref, k, "better", (delta < -1e-6).sum(), "mean", delta.mean(),
                  "CI", np.percentile(delta[idx].mean(1), [2.5, 97.5]))


if __name__ == "__main__":
    report(Path(sys.argv[1]))
