"""Print matched completed episode prefixes. Exclude any plan from an unfinished episode."""
from pathlib import Path
from statistics import median, quantiles
import sys

from dispatch import MODELS, rows


def read(folder, guided):
    episodes, times = [], []
    for r in rows(folder):
        if "plan_s" in r:
            assert r["guide"] is guided, folder
            times.append(r["plan_s"])
        if "episode" in r:
            assert r["episode"] == len(episodes)
            episodes.append(int(r["success"]))
            assert len(times) == 7 * len(episodes)
    return episodes, times


def cell(data, n):
    episodes, times = data
    t = times[:7*n]
    p95 = quantiles(t, n=100, method="inclusive")[94]
    return f"{sum(episodes[:n])}/{n} · {median(t):.2f}/{p95:.2f}"


if __name__ == "__main__":
    root = Path(sys.argv[1]) if len(sys.argv) > 1 else Path("/data3/zhangrongzhou/world-model/liumq3090")
    print("| Task | Model | Guidance off | Guidance on | Off minus on (pp) |")
    print("|---|---|---:|---:|---:|")
    for task in ("reach", "reach-wall"):
        for model in MODELS:
            name = f"liumq3090_{task}_{model}"
            on = read(root/"fp32-v1"/name, True)
            off = read(root/"fp32-no-guide-v1"/name, False)
            assert len(on[0]) == 48
            n = len(off[0])
            if not n:
                print(f"| {task} | {model} | pending | {cell(on,48)} | — |")
                continue
            delta = 100 * (sum(off[0]) - sum(on[0][:n])) / n
            print(f"| {task} | {model} | {cell(off,n)} | {cell(on,n)} | {delta:+.2f} |")
