"""One independent evaluator per idle 3090, with automatic backfill."""
import argparse
import fcntl
import json
import os
from pathlib import Path
import subprocess
import sys
import time

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1] / "jepa-wms/scripts"))
from pusht_gpu_utils import probe

TASKS = ["pointmaze", "pusht", "wall", "reach", "reach-wall"]
MODELS = ["jepa-wm", "dino-wm"]


def jobs():
    for method in ["icem"]:
        for task in TASKS:
            for model in MODELS:
                dataset = "metaworld" if task.startswith("reach") else task
                args = [dataset, model, "--planner", method]
                if dataset == "metaworld":
                    args += ["--variant", task]
                yield f"{method}_{task}_{model}", args, 48 if dataset == "metaworld" else 96


def rows(folder):
    files = list(folder.glob("*/*/*/simu_env_planning/*/planning-0.jsonl"))
    if not files:
        return []
    lines = max(files, key=lambda p: p.stat().st_mtime).read_text().splitlines(keepends=True)
    return [json.loads(line) for line in lines if line.endswith("\n")]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("root", type=Path)
    parser.add_argument("--profile", choices=["original", "fast", "balanced", "initial150"], default="original")
    subset = parser.add_mutually_exclusive_group()
    subset.add_argument("--pusht-only", action="store_true")
    subset.add_argument("--exclude-pusht", action="store_true")
    subset.add_argument("--pusht-wall", action="store_true")
    args = parser.parse_args()
    root = args.root.resolve()
    root.mkdir(exist_ok=True, parents=True)
    # A running Push-T pilot already holds "lock". A full run must hold both locks.
    locks = []
    for name, needed in (("lock", not args.exclude_pusht), ("others.lock", not args.pusht_only)):
        if needed:
            locks.append((root / name).open("a"))
            fcntl.flock(locks[-1], fcntl.LOCK_EX | fcntl.LOCK_NB)
    marker = root / "profile"
    existing = marker.read_text().strip() if marker.exists() else ("original" if list(root.glob("icem_*")) else args.profile)
    if existing != args.profile:
        parser.error("Choose a separate results directory for each iCEM profile")
    marker.write_text(args.profile)
    pending = [job for job in jobs() if not (root / job[0] / "done").exists()]
    if args.pusht_wall:
        pending = [job for job in pending if job[1][0] in ("pusht", "wall")]
    if args.pusht_only:
        pending = [job for job in pending if job[1][0] == "pusht"]
    if args.exclude_pusht:
        pending = [job for job in pending if job[1][0] != "pusht"]
    retries = set()
    active = {}
    failed = []
    allowed = os.getenv("CUDA_VISIBLE_DEVICES")
    while pending or active:
        for gpu, (process, name, count, lease) in list(active.items()):
            if process.poll() is None:
                continue
            folder = root / name
            episodes = [r["episode"] for r in rows(folder) if "episode" in r]
            ok = process.returncode == 0 and sorted(episodes) == list(range(count))
            (folder / ("done" if ok else "failed")).write_text(str(process.returncode))
            if not ok:
                if name not in retries:
                    retries.add(name)
                    pending.extend(job for job in jobs() if job[0] == name)
                    (folder / "run.log").rename(folder / "first-attempt.log")
                else:
                    failed.append(name)
            print(time.ctime(), gpu, name, "done" if ok else "failed", flush=True)
            lease.close()
            del active[gpu]
        if pending:
            try:
                cards = probe()["gpus"]
            except (OSError, ValueError, subprocess.SubprocessError) as exc:
                print(time.ctime(), "GPU preflight retry", exc, flush=True)
                time.sleep(15)
                continue
            for card in cards:
                gpu = card["index"]
                if gpu not in range(6, 10) or not pending or gpu in active or not card["idle"] or not card["name"].endswith("RTX 3090"):
                    continue
                if allowed is not None and not {str(gpu), card["uuid"]}.intersection(allowed.split(",")):
                    continue
                # mujoco-py eglshim.c allocates MAX_DEVICES=8.
                index = next((i for i, job in enumerate(pending)
                              if job[1][0] != "pointmaze" or gpu < 8), None)
                if index is None:
                    continue
                lock_dir = Path.home() / ".cache/jepa-wms-gpu-locks"
                lock_dir.mkdir(parents=True, exist_ok=True)
                lease = (lock_dir / card["uuid"]).open("a")
                try:
                    fcntl.flock(lease, fcntl.LOCK_EX | fcntl.LOCK_NB)
                except BlockingIOError:
                    lease.close()
                    continue
                name, cmd, count = pending.pop(index)
                folder = root / name
                folder.mkdir(exist_ok=True)
                (folder / "failed").unlink(missing_ok=True)
                env = dict(os.environ, CUDA_VISIBLE_DEVICES=str(gpu), JEPAWM_LOGS=str(folder),
                           OPENBLAS_NUM_THREADS="1", MKL_NUM_THREADS="1")
                with (folder / "run.log").open("w") as out:
                    proc = subprocess.Popen(["bash", str(HERE / "run.sh"), *cmd, "--icem-profile", args.profile], env=env,
                                            stdout=out, stderr=subprocess.STDOUT, pass_fds=(lease.fileno(),))
                active[gpu] = (proc, name, count, lease)
                print(time.ctime(), gpu, name, proc.pid, "queued", len(pending), flush=True)
        if active or pending:
            time.sleep(15)
    if failed:
        sys.exit(f"Failed jobs: {failed}")


if __name__ == "__main__":
    main()
