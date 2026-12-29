"""Paired rank comparisons for --audit-ranks, separate from task success."""
import json
import sys
from pathlib import Path
from statistics import mean


def load(path, count):
    files = list(path.glob("*/simu_env_planning/*/rank_audit.jsonl"))
    if len(files) != 1:
        raise ValueError(f"Expected one audit in {path}")
    rows = [json.loads(line) for line in files[0].read_text().splitlines()]
    pairs = {(x["episode"], x["k"]): x for x in rows}
    expected = {(ep, k) for ep in range(count) for k in (128, 240)}
    if len(rows) != len(expected) or pairs.keys() != expected:
        raise ValueError(f"Incomplete or repeated records under {path}")
    return pairs


def main(root):
    for task, count, failed, reference in [("pusht", 96, "dino-wm", "jepa-wm"),
                                            ("metaworld", 48, "jepa-wm", "dino-wm")]:
        a, b = [load(root / task / name, count) for name in (failed, reference)]
        for name, pairs in [(failed, a), (reference, b)]:
            for k in (128, 240):
                rows = [pairs[ep, k] for ep in range(count)]
                values = [mean(r[field] for r in rows) for field in ("rho", "oracle_rho", "overlap")]
                err = max(max(r["masked_error"].values()) for r in rows)
                print(task, name, k, "rho, scoring-only rho, top10 overlap", *(round(v, 4) for v in values),
                      "max relative error", f"{err:.3g}")
        print("Lower rho on zero-success combination at 128:", sum(
            a[i, 128]["rho"] < b[i, 128]["rho"] for i in range(count)), "/", count)
        print("Improved rho on zero-success combination at 240:", sum(
            a[i, 240]["rho"] > a[i, 128]["rho"] for i in range(count)), "/", count)


if __name__ == "__main__":
    main(Path(sys.argv[1]))
