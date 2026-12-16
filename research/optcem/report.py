"""Summarize paired records. Run with a results folder as the only argument."""
import json
import sys
from pathlib import Path
from statistics import median, quantiles


def summary(path):
    data = [json.loads(line) for line in path.read_text().splitlines(keepends=True) if line.endswith("\n")]
    pairs = [r for r in data if "episode" in r]
    checks = [r for r in data if "check" in r]
    assert [p["episode"] for p in pairs] == list(range(len(pairs)))
    print(path.stem, "completed", len(pairs), "checks", len(checks))
    if checks:
        print("max cost error", max(r["max_cost_error"] for r in checks), "min overlap", min(r["top10"] for r in checks))
    if not pairs:
        return
    for side in ("original", "optimized"):
        values = [p[side]["seconds"] for p in pairs]
        p95 = quantiles(values, n=100, method="inclusive")[94] if len(values) > 1 else values[0]
        print(side, "wins", sum(p[side]["success"] for p in pairs), "p50", round(median(values), 3),
              "p95", round(p95, 3), "peak GiB", round(max(p[side]["peak_bytes"] for p in pairs)/2**30, 3))
    print("paired median speedup", round(median(p["speedup"] for p in pairs), 4),
          "max action diff", max(p["action_max"] for p in pairs),
          "flips", sum(p["original"]["success"] != p["optimized"]["success"] for p in pairs))


if __name__ == "__main__":
    for path in sorted(Path(sys.argv[1]).glob("*.jsonl")):
        summary(path)
