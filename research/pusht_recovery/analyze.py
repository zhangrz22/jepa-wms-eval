"""Compare two fixed-task runs with an episode-weighted trajectory bootstrap."""
import argparse
import json
from pathlib import Path

import numpy as np


def load(folder):
    rows = {}
    for path in sorted(folder.glob("task_*/result.json")):
        record = json.loads(path.read_text())
        task = record["task_id"]
        if task in rows:
            raise ValueError(f"Duplicate task {task} in {folder}")
        rows[task] = record
    if not rows:
        raise ValueError(f"No complete results in {folder}")
    return rows


def summarize(reference, candidate):
    if reference.keys() != candidate.keys():
        raise ValueError("The two runs contain different task IDs")
    diffs, tags, base_times, new_times = [], [], [], []
    for task in sorted(reference):
        a, b = reference[task], candidate[task]
        for key in ("split", "trajectory_id", "offset", "planning_seed", "environment_seed",
                    "initial_frame_sha256", "goal_frame_sha256", "goal_state"):
            if a[key] != b[key]:
                raise ValueError(f"Task {task} differs in {key}")
        if a["gpu"]["uuid"] != b["gpu"]["uuid"]:
            raise ValueError(f"Task {task} ran on different GPUs")
        diffs.append(int(b["success"]) - int(a["success"]))
        tags.append(a["trajectory_id"])
        base_times.append(a["decision_seconds"])
        new_times.append(b["decision_seconds"])
    tags, diffs = np.array(tags), np.array(diffs)
    clusters = np.unique(tags)
    counts = np.array([(tags == tag).sum() for tag in clusters])
    totals = np.array([diffs[tags == tag].sum() for tag in clusters])
    draws = np.random.default_rng(20261207).integers(0, len(clusters), size=(50_000, len(clusters)))
    boot = totals[draws].sum(1) / counts[draws].sum(1)
    lo, hi = np.quantile(boot, [.025, .975])
    speedup = float(np.median(np.array(base_times) / new_times))
    return dict(tasks=len(diffs), source_trajectories=len(clusters),
                successes_reference=sum(int(r["success"]) for r in reference.values()),
                successes_candidate=sum(int(r["success"]) for r in candidate.values()),
                gains=int((diffs > 0).sum()), losses=int((diffs < 0).sum()),
                success_difference_pp=100 * diffs.mean(), cluster_95_interval_pp=[100 * lo, 100 * hi],
                reference_seconds_p50_p95=np.quantile(base_times, [.5, .95]).tolist(),
                candidate_seconds_p50_p95=np.quantile(new_times, [.5, .95]).tolist(),
                median_paired_speedup=speedup,
                meets_speed_and_noninferiority=bool(speedup >= 1.5 and lo > -.03 and np.ptp(boot) > 0))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("reference", type=Path)
    parser.add_argument("candidate", type=Path)
    args = parser.parse_args()
    print(json.dumps(summarize(load(args.reference), load(args.candidate)), indent=2))
