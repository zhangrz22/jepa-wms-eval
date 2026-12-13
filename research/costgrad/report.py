"""Summarize completed episodes, synchronized planning calls and paired outcomes."""
import argparse
import math
from pathlib import Path
from statistics import mean, median

from dispatch import jobs, rows


def quantile(xs, q):
    xs = sorted(xs)
    pos = (len(xs) - 1) * q
    lo, hi = math.floor(pos), math.ceil(pos)
    return xs[lo] + (pos - lo) * (xs[hi] - xs[lo])


def summarize(root):
    records = {}
    for name, _, n in jobs(["costgrad", "full", "random"]):
        folder = root / name
        data = rows(folder)
        plans = [r["plan_s"] for r in data if "plan_s" in r]
        episodes = [r for r in data if "episode" in r]
        outcome = {r["episode"]: int(r["success"]) for r in episodes}
        status = next((s for s in ["failed", "done"] if (folder / s).exists()),
                      "started" if folder.exists() else "queued")
        if status == "done":
            assert sorted(outcome) == list(range(n)) and len(episodes) == n and plans
            records[name] = outcome, median(plans)
        timing = "-"
        if plans:
            peak = max(r["peak_bytes"] for r in data if "peak_bytes" in r)
            timing = f"{median(plans):.2f}/{quantile(plans, .95):.2f}s {peak / 2**30:.2f}GiB"
        eta = ""
        if episodes and status == "started":
            eta = f" ~{mean(r['seconds'] for r in episodes) * (n - len(episodes)) / 60:.0f}min left"
        print(f"{name:32s} {status:8s} {len(episodes):2d}/{n} wins={sum(outcome.values()):2d} "
              f"calls={len(plans):3d} p50/p95={timing}{eta}")
    print("\nCOSTGRAD vs reference, completed pairs only")
    for name, _, n in jobs(["costgrad"]):
        for ref in ["full", "random"]:
            other = name.replace("costgrad", ref)
            if name not in records or other not in records:
                continue
            a, t = records[name]
            b, u = records[other]
            wins = sum(a[i] > b[i] for i in a)
            losses = sum(a[i] < b[i] for i in a)
            m = wins + losses
            p = min(1., 2 * sum(math.comb(m, j) for j in range(min(wins, losses) + 1)) / 2**m)
            print(f"{name:32s} vs {ref:6s} {100*(wins-losses)/n:+.2f}pp +{wins}/-{losses} "
                  f"McNemar p={p:.4f} p50 speedup={u/t:.3f}x")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("root", type=Path)
    summarize(parser.parse_args().root)
