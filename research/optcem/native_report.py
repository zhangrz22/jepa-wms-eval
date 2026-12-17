"""Publish only validated, complete original CEM runs."""
from math import isfinite
from pathlib import Path
from statistics import median, quantiles
import sys

from dispatch import rows, TASKS, MODELS


def report(root):
    timing = root.name == "timing-four-v1"
    lines = ["# Original CEM · FP32 · RTX 3090", "",
             "CUDA-synchronized agent.act in seconds. Episode means are excluded.", "",
             "| Task | Model | Success | Calls | P50 | P95 |",
             "|---|---|---:|---:|---:|---:|"]
    if timing:
        lines[2] += " Four episodes per setting. P95 is descriptive only."
        lines[4] = lines[4].replace("Success", "Episodes")
    for task in TASKS:
        for model in MODELS:
            folder = root / f"original-cem_{task}_{model}"
            if not (folder / "done").exists():
                lines.append(f"| {task} | {model} | pending | — | — | — |")
                continue
            n, calls = (48, 7) if task.startswith("reach") else (96, 1)
            if timing:
                n = 4
            times, wins, episodes = [], 0, 0
            warmed = set()
            for row in rows(folder):
                if "sampler" in row:
                    assert row["sampler"] == "original-cem"
                    assert row["precision"] == "highest" and not row["cudnn_tf32"]
                    assert row["candidates"] == (4500 if calls == 7 else 9000)
                    warmed.add(row["horizon"])
                elif "plan_s" in row:
                    assert row["horizon"] in warmed
                    assert isfinite(row["plan_s"]) and row["plan_s"] > 0
                    times.append(row["plan_s"])
                elif "episode" in row:
                    assert row["episode"] == episodes and row["success"] in (0, 1)
                    episodes += 1
                    assert len(times) == episodes*calls
                    wins += int(row["success"])
            assert episodes == n and len(times) == n*calls
            tail = quantiles(times, n=100, method="inclusive")[94]
            result = str(n) if timing else f"{wins}/{n}"
            lines.append(f"| {task} | {model} | {result} | {len(times)} | {median(times):.2f} | {tail:.2f} |")
    return "\n".join(lines) + "\n"


if __name__ == "__main__":
    print(report(Path(sys.argv[1])), end="")
