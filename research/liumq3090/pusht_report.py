"""Choose by the first 24 cases only. Remaining cases are exploratory replication."""
from pathlib import Path
from statistics import median, quantiles
from dispatch import rows

base = Path("/data3/zhangrongzhou/world-model/liumq3090")
root = base / "pusht-jepa-v1"


def load(folder):
    records = rows(folder)
    calls = [r for r in records if "plan_s" in r]
    episodes = [r for r in records if "episode" in r]
    assert len(episodes) <= len(calls) <= len(episodes) + 1
    assert all(i == r["episode"] for i, r in enumerate(episodes))
    return [(int(e["success"]), c["plan_s"], c["did_restart"], c["total_pred_steps"])
            for e, c in zip(episodes, calls)]


def score(data):
    return sum(r[0] for r in data), median(r[1] for r in data)


if __name__ == "__main__":
    ref = load(base / "fp32-v1/liumq3090_pusht_jepa-wm")
    assert len(ref) == 96 and score(ref)[0] == 68
    runs = {arm: load(root / arm) for arm in ("std80", "std120", "elite8")}
    print("# Push-T × JEPA-WM, FP32 SPAR\n")
    print("std80/120 change initial scale to 0.8/1.2. elite8 keeps eight elites instead of five.")
    print("Choose by wins then lower P50 on episodes 0–23, requiring more wins and P50 ≤ 105% of reference.")
    print("Episodes 24–95 exclude screening cases. Previously inspected benchmark, single seed.\n")
    print({k: len(v) for k, v in runs.items()})
    n = min(map(len, runs.values()))
    if n >= 24:
        w, t = score(ref[:24])
        eligible = [(a, -b, k) for k, v in runs.items() for a, b in [score(v[:24])] if a > w and b <= 1.05*t]
        print("\nSelected", max(eligible)[2] if eligible else "none")
    for label, start, end in [("Screen", 0, min(n, 24)), ("Remaining", 24, n), ("Combined", 0, n)]:
        if end <= start or (label == "Combined" and n <= 24):
            continue
        print(f"\n## {label} ({end-start} episodes)\n")
        print("| Arm | Wins | Gained | Lost | P50 s | P95 s | Restarts | Predictor steps |")
        print("|---|---:|---:|---:|---:|---:|---:|---:|")
        for k, v in dict(reference=ref, **runs).items():
            subset = v[start:end]
            w, t = score(subset)
            delta = [x[0]-y[0] for x,y in zip(subset,ref[start:end])]
            times = [r[1] for r in subset]
            tail = quantiles(times, n=100, method="inclusive")[94] if len(times)>1 else t
            print(f"| {k} | {w} | {delta.count(1)} | {delta.count(-1)} | {t:.2f} | {tail:.2f} | "
                  f"{sum(r[2] for r in subset)} | {sum(r[3] for r in subset)} |")
