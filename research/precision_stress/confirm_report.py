"""Report source-paired physical outcomes and synchronized planning latency."""
import argparse
import json
from pathlib import Path

import numpy as np


def report(folder):
    tasks = json.loads(Path(__file__).with_name("confirmation.json").read_text())
    rows = []
    for task in tasks:
        row = json.loads((folder / f"{task['task_id']}.json").read_text())
        assert row["task"] == task
        rows.append(row)
    assert len(set(t["trajectory_id"] for t in tasks)) == len(tasks) == 96
    rng = np.random.default_rng(20261210)
    indices = rng.integers(len(rows), size=(10000, len(rows)))
    for method in ("fixed16", "top14", "top12", "reuse12"):
        seconds = np.array([r[method]["seconds"] for r in rows])
        ratios = [r["top14"]["seconds"] / r[method]["seconds"] for r in rows]
        lo, hi = np.quantile(np.median(np.array(ratios)[indices], axis=1), [.025, .975])
        matches = {k: sum(r[method][k] == r["fixed16"][k] for r in rows)
                   for k in ("orders", "action", "success")}
        wins = sum(r[method]["success"] for r in rows)
        print(f"{method} wins={wins} matches={matches} p50={np.median(seconds):.3f} "
              f"p95={np.quantile(seconds,.95):.3f} speed_vs_top14={np.median(ratios):.5f} "
              f"interval=[{lo:.5f},{hi:.5f}]")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("folder", type=Path)
    report(parser.parse_args().folder)
