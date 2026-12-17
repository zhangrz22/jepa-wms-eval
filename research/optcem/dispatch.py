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
    method = os.environ.get("OPTCEM_METHOD", "optcem")
    if method == "ablation":
        from ablation import ARMS
        for task in ("pointmaze", "pusht", "wall"):
            for arm in ARMS:
                for model in reversed(MODELS):
                    yield f"{arm}_{task}_{model}", [task, model, "--planner", arm], 96
        return
    if method not in ("optcem", "optcem-spectral", "mppi", "cem-gd", "gradcem"):
        raise ValueError("Unknown OPTCEM_METHOD")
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
    args = parser.parse_args()
    root = args.root.resolve()
    root.mkdir(exist_ok=True, parents=True)
    lock = (root / "lock").open("a")
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    pending = [job for job in jobs() if not (root / job[0] / "done").exists()]
    retries = set()
    active = {}
    failed = []
    allowed = os.getenv("CUDA_VISIBLE_DEVICES", "6,7,8,9")
    while pending or active:
        for gpu, (process, name, count) in list(active.items()):
            if process.poll() is None:
                continue
            folder = root / name
            data = rows(folder)
            episodes = [r["episode"] for r in data if "episode" in r]
            ok = process.returncode == 0 and sorted(episodes) == list(range(count))
            ok = ok and sum("plan_s" in r for r in data) == count * (7 if count == 48 else 1)
            (folder / ("done" if ok else "failed")).write_text(str(process.returncode))
            if not ok:
                if name not in retries:
                    retries.add(name)
                    pending.extend(job for job in jobs() if job[0] == name)
                    (folder / "run.log").rename(folder / "first-attempt.log")
                else:
                    failed.append(name)
            print(time.ctime(), gpu, name, "done" if ok else "failed", flush=True)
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
                if os.getenv("OPTCEM_METHOD") == "ablation" and gpu not in (6, 7, 8, 9):
                    continue
                if not pending or gpu in active or not card["idle"] or not card["name"].endswith("RTX 3090"):
                    continue
                if not {str(gpu), card["uuid"]}.intersection(allowed.split(",")):
                    continue
                # mujoco-py eglshim.c allocates MAX_DEVICES=8.
                index = next((i for i, job in enumerate(pending)
                              if job[1][0] != "pointmaze" or gpu < 8), None)
                if index is None:
                    continue
                name, cmd, count = pending.pop(index)
                folder = root / name
                folder.mkdir(exist_ok=True)
                (folder / "failed").unlink(missing_ok=True)
                env = dict(os.environ, CUDA_VISIBLE_DEVICES=str(gpu), JEPAWM_LOGS=str(folder),
                           OPENBLAS_NUM_THREADS="1", MKL_NUM_THREADS="1")
                with (folder / "run.log").open("w") as out:
                    proc = subprocess.Popen(["bash", str(HERE / "benchmark.sh"), *cmd], env=env,
                                            stdout=out, stderr=subprocess.STDOUT)
                active[gpu] = (proc, name, count)
                print(time.ctime(), gpu, name, proc.pid, "queued", len(pending), flush=True)
        if active or pending:
            time.sleep(15)
    if failed:
        sys.exit(f"Failed jobs: {failed}")


if __name__ == "__main__":
    main()
