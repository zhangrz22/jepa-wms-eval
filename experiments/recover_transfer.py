"""Reassemble an interrupted transfer run, retrying GPU contention only."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time

from branch_study import ROOT, idle_card, save, summarize


def recover(source, destination, split, model, arms, rank, total, *, label=None):
    """Use a verified prefix, or start a not-yet-launched stage with source=None."""
    folder = label or split
    previous = source / folder if source is not None else None
    status = f"exit_{rank}"
    filename = f"plans_{rank}of{total}.jsonl"
    logname = f"run_{rank}.log"
    attempt = 0
    while True:
        if previous is not None:
            while not (previous / status).exists():
                if source is not None and previous == source / folder and (source / "queue.exit").exists():
                    raise RuntimeError(f"Original job ended without a shard status: {previous / status}")
                time.sleep(20)
            if (previous / status).read_text().strip() == "0":
                break
            log = (previous / logname).read_text()
            if not any(reason in log for reason in ("RuntimeError: Another process joined the GPU",
                                                    "RuntimeError: Expected one idle GPU selected by UUID")):
                raise RuntimeError(f"Not a contention failure: {previous / logname}")
        attempt += 1
        prefix = f"attempt_{folder}" if label else "retry"
        out = destination / f"{prefix}_{rank}_{attempt}"
        out.mkdir()
        cmd = [sys.executable, "-u", str(ROOT / "experiments/compare_plans.py"), "--exclusive",
               "--model", model, "--split", split, "--shard", f"{rank}/{total}",
               "--out", str(out), "--arms", *arms]
        has_prefix = previous is not None and (previous / filename).exists()
        if has_prefix:
            cmd.extend(["--resume-from", str(previous)])
        with idle_card(True) as uuid, (out / logname).open("x") as stream:
            print(f"Retry {split} rank {rank}, attempt {attempt}", flush=True)
            p = subprocess.Popen(cmd, cwd=ROOT, env=dict(os.environ, JEPAWM_LOGS=str(destination),
                                 CUDA_VISIBLE_DEVICES=uuid), stdout=stream, stderr=subprocess.STDOUT)
            save(out / f"launch_{rank}.json", dict(command=cmd, gpu=uuid, pid=p.pid, start=time.time()))
            rc = p.wait()
            (out / status).write_text(f"{rc}\n")
        # A preflight failure has no file. Retain the last verified prefix.
        if rc and not (out / filename).exists() and has_prefix:
            shutil.copyfile(previous / filename, out / filename)
        previous = out
    for name in (filename, f"launch_{rank}.json", logname, status):
        shutil.copy2(previous / name, destination / folder / name)
    print(f"Accepted {split} rank {rank} from {previous}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("destination", type=Path)
    parser.add_argument("--split", required=True)
    parser.add_argument("--workers", type=int, default=3)
    args = parser.parse_args()
    src, dst = args.source.resolve(), args.destination.resolve()
    assert (src / "smoke/exit_3").read_text().strip() == "0"
    smoke, = (src / "smoke").glob("plans_*.jsonl")
    first = json.loads(smoke.read_text())
    model, arms = first["model"], list(first["specs"])
    dst.mkdir()
    shutil.copytree(src / "manifests", dst / "manifests")
    (dst / args.split).mkdir()
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        jobs = [pool.submit(recover, src, dst, args.split, model, arms, rank, args.workers)
                for rank in range(args.workers)]
        for job in jobs:
            job.result()
    summarize(dst, args.split, model)
    print("All shards checked", flush=True)


if __name__ == "__main__":
    main()
