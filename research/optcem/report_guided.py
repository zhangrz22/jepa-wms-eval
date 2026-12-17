"""Compare the common completed Reach-Wall prefix, including hand feedback time."""
import json
from pathlib import Path
from statistics import median, quantiles

BASE = Path("/data3/zhangrongzhou/world-model")


def read(folder, guided):
    files = list(folder.glob("metaworld/*/*/simu_env_planning/reach-wall/planning-0.jsonl"))
    if not files:
        return [], []
    if len(files) != 1:
        raise ValueError(f"Ambiguous records in {folder}")
    wins, times = [], []
    for line in files[0].read_text().splitlines(keepends=True):
        if not line.endswith("\n"):
            break
        row = json.loads(line)
        if "plan_s" in row:
            assert row.get("guide", False) is guided and row["plan_s"] > 0
            times.append(row["plan_s"])
        if "episode" in row:
            assert row["episode"] == len(wins) and len(times) == 7 * (len(wins) + 1)
            wins.append(int(row["success"]))
    return wins, times


def report(model, directory):
    data = {}
    for method in ("optcem", "optcem-spectral", "icem", "mppi", "gradcem", "liumq3090"):
        key = f"{method}_reach-wall_{model}"
        ours = method == "liumq3090"
        profile = "fp32-no-guide-v1" if ours else "balanced-v1" if method == "icem" else "fp32-v1"
        off, _ = read(BASE / method / profile / key, False)
        folder = BASE / method / "fp32-v1" / key if ours else BASE / directory / method
        retry = folder.with_name(folder.name + "-retry")
        on, times = read(retry if retry.exists() else folder, True)
        assert len(off) == 48 and len(on) <= 48
        data[method] = off, on, times
    n = min(len(on) for _, on, _ in data.values())
    print(f"## Reach-Wall {model}, first {n} common episodes")
    if not n:
        return
    ref = median(data["liumq3090"][2][:7*n])
    print("\n| Method | Completed | Off wins | On wins | On P50 (s) | On P95 (s) | Ours speedup |")
    print("|---|---:|---:|---:|---:|---:|---:|")
    for method, (off, on, times) in data.items():
        p50 = median(times[:7*n])
        p95 = quantiles(times[:7*n], n=100, method="inclusive")[94]
        print(f"| {method} | {len(on)}/48 | {sum(off[:n])} | {sum(on[:n])} | "
              f"{p50:.2f} | {p95:.2f} | {p50/ref:.2f}× |")
    print()


if __name__ == "__main__":
    report("jepa-wm", "reach-guide-v1")
    report("dino-wm", "reach-guide-dino-v1")
