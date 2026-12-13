"""Reproduce the Push-T component comparisons on idle RTX 5090s."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import json
import os
from pathlib import Path
import subprocess
import sys
import time

from branch_study import ROOT, SPLITS, idle_card, save, summarize


ARMS = ("base", "quick150", "no_adam", "adam_only", "no_restart",
        "no_gate", "spectral96", "spectral150", "spectral300")


def shard(root, split, label, rank, total, arms):
    out = root / label
    cmd = [sys.executable, "-u", str(ROOT / "experiments/compare_plans.py"), "--exclusive",
           "--split", split, "--shard", f"{rank}/{total}", "--out", str(out), "--arms", *arms]
    with idle_card(True) as uuid, (out / f"run_{rank}.log").open("x") as log:
        p = subprocess.Popen(cmd, cwd=ROOT, env=dict(os.environ, JEPAWM_LOGS=str(root),
                             CUDA_VISIBLE_DEVICES=uuid), stdout=log, stderr=subprocess.STDOUT)
        save(out / f"launch_{rank}.json", dict(command=cmd, gpu=uuid, pid=p.pid, start=time.time()))
        rc = p.wait()
        (out / f"exit_{rank}").write_text(f"{rc}\n")
        if rc:
            raise RuntimeError(f"{label} shard {rank} exited with {rc}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("--workers", type=int, default=3)
    parser.add_argument("--arms", nargs="+", default=ARMS)
    parser.add_argument("--splits", nargs="+", default=["dev21", *SPLITS])
    args = parser.parse_args()
    root = args.root.resolve()
    (root / "smoke").mkdir()
    shard(root, "dev21", "smoke", 3, 21, args.arms)
    row = json.loads((root / "smoke/plans_3of21.jsonl").read_text())
    assert row["ep_id"] == 3 and list(row["specs"]) == list(args.arms)
    assert list(row["results"]) == row["order"] and set(row["results"]) == set(args.arms)
    if set(ARMS).issubset(args.arms):
        r = row["results"]
        assert not r["no_gate"]["elite_handoff"]
        for i, name in enumerate(("no_adam", "adam_only", "no_restart")):
            assert not r[name]["did_restart"]
            assert r[name]["cem_best_cost"] == r["spectral150"]["cem_best_cost"]
            assert r[name]["total_candidates"] == r[name]["cem_iters"] * 150 + (0, 88, 96)[i]
    print("Smoke passed", flush=True)
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        for split in args.splits:
            (root / split).mkdir()
            print(split, "starting", flush=True)
            jobs = [pool.submit(shard, root, split, split, i, args.workers, args.arms)
                    for i in range(args.workers)]
            for job in jobs:
                job.result()
            summarize(root, split)
            print(split, "complete", flush=True)


if __name__ == "__main__":
    main()
