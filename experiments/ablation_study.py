"""Reproduce component and transfer comparisons on idle RTX 5090s."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import json
import os
from pathlib import Path
import subprocess
import sys
import time

from branch_study import ROOT, SPLITS, idle_card, save, summarize
from main_method import resolve_arms


ARMS = ("base", "quick150", "no_adam", "adam_only", "no_restart",
        "no_gate", "spectral96", "spectral150", "spectral300")


def shard(root, split, label, rank, total, arms, model):
    out = root / label
    cmd = [sys.executable, "-u", str(ROOT / "experiments/compare_plans.py"), "--exclusive",
           "--model", model, "--split", split, "--shard", f"{rank}/{total}", "--out", str(out), "--arms", *arms]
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
    parser.add_argument("--model", default="dino-wm", choices=["dino-wm", "jepa-wm"])
    parser.add_argument("--arms", nargs="+", default=ARMS,
                        help="Use main to include the current strong reference for each model and task")
    parser.add_argument("--splits", nargs="+", default=["dev21", *SPLITS])
    args = parser.parse_args()
    by_split = {split: resolve_arms(args.arms, args.model, split) for split in args.splits}
    for split, names in by_split.items():
        if len(set(names)) != len(names):
            parser.error(f"--arms must be distinct after resolving main on {split}")
    root = args.root.resolve()
    (root / "smoke").mkdir()
    first = args.splits[0]
    smoke_arms = by_split[first]
    smoke, n = ("dev21", 21)
    if first.startswith("mw_"):
        smoke, n = first, 48
    elif first == "train185":
        smoke, n = first, 185
    shard(root, smoke, "smoke", 3, n, smoke_arms, args.model)
    row = json.loads((root / f"smoke/plans_3of{n}.jsonl").read_text())
    assert row["ep_id"] == 3 and list(row["specs"]) == smoke_arms
    assert row["model"] == args.model and row["split"] == smoke
    assert list(row["results"]) == row["order"] and set(row["results"]) == set(smoke_arms)
    if not first.startswith("mw_") and set(ARMS).issubset(smoke_arms):
        r = row["results"]
        assert not r["no_gate"]["elite_handoff"]
        for i, name in enumerate(("no_adam", "adam_only", "no_restart")):
            assert not r[name]["did_restart"]
            assert r[name]["cem_best_cost"] == r["spectral150"]["cem_best_cost"]
            assert r[name]["total_candidates"] == r[name]["cem_iters"] * 150 + (0, 88, 96)[i]
    if "taper" in smoke_arms and "spectral300" in smoke_arms and not first.startswith("mw_"):
        r = row["results"]
        assert r["taper"]["iter0_min_cost"] == r["spectral300"]["iter0_min_cost"]
        assert r["taper"]["cem_iters"] - 5 * r["taper"]["did_restart"] > 2
        for name in ("wide_no_adam", "wide_adam_only", "wide_no_restart"):
            if name in r:
                assert r[name]["cem_best_cost"] == r["spectral300"]["cem_best_cost"]
    print("Smoke passed", flush=True)
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        for split in args.splits:
            (root / split).mkdir()
            print(split, "starting", flush=True)
            jobs = [pool.submit(shard, root, split, split, i, args.workers, by_split[split], args.model)
                    for i in range(args.workers)]
            for job in jobs:
                job.result()
            summarize(root, split, args.model)
            print(split, "complete", flush=True)


if __name__ == "__main__":
    main()
