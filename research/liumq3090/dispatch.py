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

NO_GUIDE = os.getenv("LIUMQ_NO_GUIDE") == "1"
TASKS = ["pointmaze", "pusht", "wall", "reach", "reach-wall"]
MODELS = ["jepa-wm", "dino-wm"]


def jobs():
    if os.getenv("SPAR_PUSHT_SWEEP") == "1":
        if NO_GUIDE or os.getenv("MW_PROFILE"):
            raise ValueError("Use the Push-T sweep in isolation")
        for arm in ("std80", "std120", "elite8"):
            yield arm, ["pusht", "jepa-wm", "--planner", "liumq3090", "--pusht-profile", arm], 96
        return
    profile = os.getenv("MW_PROFILE")
    if profile:
        assert NO_GUIDE
        from sweep import ARMS, DEV, ALL
        dev = profile == "screen"
        assert dev or profile in ARMS
        for arm in (ARMS if dev else [profile]):
            for task, model in (DEV if dev else ALL):
                args = ["metaworld", model, "--planner", "liumq3090", "--variant", task,
                        "--no-hand-guidance", "--mw-profile", arm]
                if dev:
                    args.append("--mw-dev12")
                yield f"{arm}_{task}_{model}", args, 12 if dev else 48
        return
    for method in ["liumq3090"]:
        for task in (["reach", "reach-wall"] if NO_GUIDE else TASKS):
            for model in MODELS:
                dataset = "metaworld" if task.startswith("reach") else task
                args = [dataset, model, "--planner", method]
                if dataset == "metaworld":
                    args += ["--variant", task]
                if NO_GUIDE:
                    args.append("--no-hand-guidance")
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
    allowed = os.getenv("CUDA_VISIBLE_DEVICES")
    # Give iCEM priority until its last job is dispatched. Never race its backfill.
    prior = root.parents[1] / "icem/v1"
    print(time.ctime(), "Waiting for iCEM backfill", flush=True)
    while prior.exists() and len(list(prior.glob("icem_*/run.log"))) < 10:
        state = subprocess.check_output(["systemctl", "--user", "show", "icem-v1.service",
                                         "-p", "ActiveState", "--value"], text=True).strip()
        if state in ("failed", "inactive"):
            break
        time.sleep(15)
    while pending or active:
        for gpu, (process, name, count, lease) in list(active.items()):
            if process.poll() is None:
                continue
            folder = root / name
            records = rows(folder)
            episodes = [r["episode"] for r in records if "episode" in r]
            ok = process.returncode == 0 and sorted(episodes) == list(range(count))
            if NO_GUIDE:
                calls = [r for r in records if "plan_s" in r]
                ok = ok and len(calls) == count * 7 and all(r.get("guide") is False for r in calls)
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
                if (not NO_GUIDE and gpu not in range(6, 10)) or not pending or gpu in active or not card["idle"] or not card["name"].endswith("RTX 3090"):
                    continue
                if allowed is not None and not {str(gpu), card["uuid"]}.intersection(allowed.split(",")):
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
                    proc = subprocess.Popen(["bash", str(HERE / "run.sh"), *cmd], env=env,
                                            stdout=out, stderr=subprocess.STDOUT, pass_fds=(lease.fileno(),))
                active[gpu] = (proc, name, count, lease)
                print(time.ctime(), gpu, name, proc.pid, "queued", len(pending), flush=True)
        if active or pending:
            time.sleep(15)
    if failed:
        sys.exit(f"Failed jobs: {failed}")


if __name__ == "__main__":
    main()
