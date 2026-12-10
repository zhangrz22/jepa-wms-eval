"""Analyze Stage-2 21-episode diagnostic dump: convergence curves, horizon correlations, offline stopping search."""
import argparse
import json
from pathlib import Path

import numpy as np


def load_diag(out_dir: Path):
    records = []
    for p in sorted(out_dir.glob("diag_shard_*.jsonl")):
        for line in p.read_text().splitlines():
            if line.strip():
                records.append(json.loads(line))
    records.sort(key=lambda r: r["ep_id"])
    return records


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--out_dir", required=True)
    args = parser.parse_args()
    recs = load_diag(Path(args.out_dir))
    n = len(recs)
    print(f"Loaded {n} diagnostic episodes from {args.out_dir}")
    if not recs:
        return

    # 1. Success curve across iterations 1..30
    print("\n=== 1. Success Rate by Iteration (1..30) ===")
    for t in [1, 3, 5, 8, 10, 12, 15, 18, 20, 25, 30]:
        s = sum(int(r["replay_by_iter"][t - 1]["success"]) for r in recs)
        s30_lost = [r["ep_id"] for r in recs if r["replay_by_iter"][29]["success"] and not r["replay_by_iter"][t - 1]["success"]]
        s30_gain = [r["ep_id"] for r in recs if not r["replay_by_iter"][29]["success"] and r["replay_by_iter"][t - 1]["success"]]
        print(f"  iter {t:2d}: {s:2d}/{n} ({s/n*100:5.1f}%) | lost_vs_30={s30_lost} | gain_vs_30={s30_gain}")

    # 2. Per-episode convergence profile
    print("\n=== 2. Per-Episode Profile ===")
    print("  ep traj | s@10 s@15 s@20 s@30 | first_s stable_s | std@8  std@12 std@16 | dL2@8  dL2@12 dL2@16 | pos@30 ang@30")
    for r in recs:
        succs = [bool(x["success"]) for x in r["replay_by_iter"]]
        first_s = next((i + 1 for i, ok in enumerate(succs) if ok), -1)
        # Earliest iter after which it stays True through iter 30
        stable_s = -1
        if succs[-1]:
            for i in range(len(succs)):
                if all(succs[i:]):
                    stable_s = i + 1
                    break
        it = r["iter_records"]
        print(
            f"  {r['ep_id']:2d}  {r['traj_id']:2d}  |   {int(succs[9])}    {int(succs[14])}    {int(succs[19])}    {int(succs[29])}  | "
            f"  {first_s:3d}      {stable_s:3d}   | "
            f"{it[7]['std_mean']:5.3f}  {it[11]['std_mean']:5.3f}  {it[15]['std_mean']:5.3f} | "
            f"{it[7]['mean_delta_l2']:5.3f}  {it[11]['mean_delta_l2']:5.3f}  {it[15]['mean_delta_l2']:5.3f} | "
            f"{r['replay_by_iter'][29]['pos_diff']:6.1f} {r['replay_by_iter'][29]['angle_diff_deg']:5.1f}"
        )

    # 3. Intermediate horizon ranking correlation
    print("\n=== 3. Intermediate Horizon Screening Quality (mean across all episodes) ===")
    corr_iters = sorted(recs[0]["horizon_corrs"].keys(), key=int)
    for itr_s in corr_iters:
        print(f"  -- Iteration {int(itr_s)+1} --")
        for h_s in ["1", "2", "3", "4", "5"]:
            sp = np.mean([r["horizon_corrs"][itr_s][h_s]["spearman"] for r in recs])
            r60 = np.mean([r["horizon_corrs"][itr_s][h_s]["top10_in_60"] for r in recs])
            r100 = np.mean([r["horizon_corrs"][itr_s][h_s]["top10_in_100"] for r in recs])
            r150 = np.mean([r["horizon_corrs"][itr_s][h_s]["top10_in_150"] for r in recs])
            b100 = np.mean([r["horizon_corrs"][itr_s][h_s]["best_in_100"] for r in recs])
            print(f"    h={h_s}: spearman={sp:+.3f} | top10_in_60={r60:.2f} | top10_in_100={r100:.2f} | top10_in_150={r150:.2f} | best_in_100={b100:.2f}")

    # 4. Offline simulation of early stopping rules
    print("\n=== 4. Offline Early-Stopping Sweep on dev21 (vs 30-iter) ===")
    base_succ = sum(int(r["replay_by_iter"][29]["success"]) for r in recs)
    candidates = []
    for min_it in [6, 8, 10]:
        for pat in [1, 2, 3]:
            for std_tol in [0.05, 0.08, 0.12, 0.18, 0.25, 0.35]:
                for d_tol in [0.05, 0.10, 0.20, 0.35, 0.60, 99.0]:
                    iters_used = []
                    succ = 0
                    lost = 0
                    gained = 0
                    for r in recs:
                        streak = 0
                        stop_t = 30
                        for idx, ir in enumerate(r["iter_records"]):
                            if (idx + 1) < min_it:
                                continue
                            if ir["std_mean"] <= std_tol and ir["mean_delta_l2"] <= d_tol:
                                streak += 1
                                if streak >= pat:
                                    stop_t = idx + 1
                                    break
                            else:
                                streak = 0
                        iters_used.append(stop_t)
                        s_stop = bool(r["replay_by_iter"][stop_t - 1]["success"])
                        s_30 = bool(r["replay_by_iter"][29]["success"])
                        succ += int(s_stop)
                        if s_30 and not s_stop:
                            lost += 1
                        if not s_30 and s_stop:
                            gained += 1
                    mean_it = float(np.mean(iters_used))
                    med_speedup = float(np.median([30.0 / x for x in iters_used]))
                    candidates.append((lost, -succ, mean_it, -med_speedup, min_it, pat, std_tol, d_tol, succ, gained, iters_used))

    candidates.sort()
    print(f"  Base 30-iter succ: {base_succ}/{n}. Top zero/low-loss configs:")
    shown = set()
    cnt = 0
    for lost, _ns, mean_it, neg_sp, min_it, pat, std_tol, d_tol, succ, gained, iters_used in candidates:
        key = (lost, succ, round(mean_it, 1))
        if key in shown:
            continue
        shown.add(key)
        print(
            f"  min={min_it:2d} pat={pat} std<={std_tol:4.2f} dL2<={d_tol:5.2f} -> "
            f"succ={succ:2d}/{n} (lost={lost}, gain={gained}) | avg_it={mean_it:4.1f} | "
            f"med_sp={-neg_sp:4.2f}x | iters_range=[{min(iters_used)},{max(iters_used)}]"
        )
        cnt += 1
        if cnt >= 15:
            break


if __name__ == "__main__":
    main()
