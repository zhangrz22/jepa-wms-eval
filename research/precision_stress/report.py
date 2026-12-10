"""Summarize full-path coverage and source-level binomial uncertainty."""
import argparse
import json
from pathlib import Path

from scipy.stats import beta


def report(folder):
    manifest = json.loads(Path(__file__).with_name("tasks.json").read_text())
    sources = {}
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
    for k in (10, 12, 14, 20):
        n = len(sources)
        misses = sum(v > k for v in sources.values())
        upper = 1 if misses == n else beta.ppf(.95, misses + 1, n - misses)
        print(f"width={k} missed_pools={sum(p[2]>k for p in pools)}/{len(pools)} "
              f"missed_sources={misses}/{n} one_sided_95pct_upper={upper:.4f}")
    for i in range(1, 17):
        group = [p for p in pools if p[0] == i]
        print(f"round={i} pool={group[0][1]} max_width={max(p[2] for p in group)}")
    failures = [gap for width, gap in calibration if width > 14]
    if failures:
        threshold = max(failures)
        alerts = [p for p in pools if p[3] <= threshold]
        print(f"calibration_threshold={threshold} alerts={len(alerts)} "
              f"detected_failures={sum(p[2]>14 for p in alerts)}")
    else:
        print("No calibration failures at width 14. Alarm uncalibrated.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("folder", type=Path)
    report(parser.parse_args().folder)
