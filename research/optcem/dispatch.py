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
    if method not in ("original-cem", "optcem", "optcem-spectral", "mppi", "gradcem"):
        raise ValueError("Unknown OPTCEM_METHOD")
    timing = method == "original-cem" and os.getenv("CEM_TIMING_FOUR") == "1"
    for task in TASKS:
        for model in MODELS:
            dataset = "metaworld" if task.startswith("reach") else task
            args = [dataset, model, "--planner", method]
            if dataset == "metaworld":
                args += ["--variant", task]
            if timing:
                args.append("--timing-four")
            yield f"{method}_{task}_{model}", args, 4 if timing else (48 if dataset == "metaworld" else 96)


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
    if os.getenv("CEM_TIMING_FOUR") == "1":
        if root.name != "timing-four-v1" or os.getenv("OPTCEM_METHOD") != "original-cem":
            raise ValueError("Use a separate original-cem/timing-four-v1 directory")
    root.mkdir(exist_ok=True, parents=True)
    lock = (root / "lock").open("a")
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    pending = [job for job in jobs() if not (root / job[0] / "done").exists()]
    retries = set()
    active = {}
    failed = []
    allowed = os.getenv("CUDA_VISIBLE_DEVICES", "6,7,8,9")

    def publish():
        if os.getenv("OPTCEM_METHOD") == "original-cem":
            from native_report import report
            tmp = root / "summary.md.tmp"
            tmp.write_text(report(root))
            tmp.replace(root / "summary.md")

    publish()
    if os.getenv("OPTCEM_METHOD") == "original-cem":
        prior = root.parents[1] / "liumq3090/fp32-no-guide-v1"
        print(time.ctime(), "Native CEM jobs pending:", len(pending), flush=True)
        while prior.exists() and len(list(prior.glob("liumq3090_*/run.log"))) < 4:
            state = subprocess.run(["systemctl", "--user", "is-active", "jepa-mw-no-guide-v1"],
                                   capture_output=True, text=True)
            if state.stdout.strip() != "active":
                break
            time.sleep(15)
        print(time.ctime(), "Polling for idle GPUs", flush=True)

    while pending or active:
        for gpu, (process, name, count, lease) in list(active.items()):
            if process.poll() is None:
                continue
            folder = root / name
            data = rows(folder)
            episodes = [r["episode"] for r in data if "episode" in r]
            ok = process.returncode == 0 and sorted(episodes) == list(range(count))
            ok = ok and sum("plan_s" in r for r in data) == count * (7 if "_reach" in name else 1)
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
            publish()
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
                # Reserve before spawning, including the interval before CUDA initialization.
                lease_dir = Path.home() / ".cache" / "jepa-wms-gpu-locks"
                lease_dir.mkdir(parents=True, exist_ok=True)
                lease = (lease_dir / card["uuid"]).open("a")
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
                if cmd[0] == "metaworld":
                    env["MUJOCO_EGL_DEVICE_ID"] = str(gpu)
                with (folder / "run.log").open("w") as out:
                    proc = subprocess.Popen(["bash", str(HERE / "benchmark.sh"), *cmd], env=env,
                                            stdout=out, stderr=subprocess.STDOUT, pass_fds=(lease.fileno(),))
                active[gpu] = (proc, name, count, lease)
                print(time.ctime(), gpu, name, proc.pid, "queued", len(pending), flush=True)
        if active or pending:
            time.sleep(15)
    if failed:
        sys.exit(f"Failed jobs: {failed}")


if __name__ == "__main__":
    main()
