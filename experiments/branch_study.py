"""One-shot comparison on one idle 5090. Keep each validation manifest separate."""
import argparse
from contextlib import contextmanager
import fcntl
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import time

from audit_plans import compare, load_run

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "jepa-wms/scripts"))
from pusht_gpu_utils import probe

REFERENCES = ("spectrum", "reuse12", "rescue")
METHODS = (*REFERENCES, "spectral150", "spectral300")
SPLITS = ("val96_seed1_r8", "main96")


@contextmanager
def idle_card(wait):
    print("Checking for one idle RTX 5090", flush=True)
    while True:
        for g in probe()["gpus"]:
            if not g["idle"] or not g["name"].endswith("5090"):
                continue
            uuid = g["uuid"]
            with open(f"/tmp/pusht-{uuid}.lock", "a") as lock:
                try:
                    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
                except BlockingIOError:
                    continue
                if any(c["uuid"] == uuid and c["idle"] for c in probe()["gpus"]):
                    yield uuid
                    return
        if not wait:
            raise RuntimeError("No idle RTX 5090")
        time.sleep(60)


def save(path, data):
    temp = path.with_suffix(".tmp")
    temp.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n")
    temp.replace(path)


def run_stage(root, label, split, arms, wait):
    out = root / label
    out.mkdir()
    shard = "3/21" if label == "smoke" else "0/1"
    cmd = [sys.executable, "-u", str(ROOT / "experiments/compare_plans.py"), "--exclusive",
           "--split", split, "--shard", shard, "--out", str(out), "--arms", *arms]
    with idle_card(wait) as uuid, (out / "run.log").open("x") as log:
        print(label, "starting", flush=True)
        p = subprocess.Popen(cmd, cwd=ROOT, env=dict(os.environ, JEPAWM_LOGS=str(root),
                             CUDA_VISIBLE_DEVICES=uuid), stdout=log, stderr=subprocess.STDOUT)
        save(out / "launch.json", dict(command=cmd, gpu=uuid, pid=p.pid, start=time.time()))
        rc = p.wait()
        (out / f"exit_{shard.split('/')[0]}").write_text(f"{rc}\n")
        if rc:
            raise RuntimeError(f"{label} exited with {rc}, see {out / 'run.log'}")
    if label == "smoke":
        row = json.loads((out / "plans_3of21.jsonl").read_text())
        assert row["ep_id"] == 3 and tuple(row["specs"]) == arms
        assert row["results"]["rescue"]["tried_correlated"]
        for width in (150, 300):
            key = f"spectral{width}"
            assert row["specs"][key]["cem_samples"] == width
            assert row["results"][key]["spectral_steps"] == 30
        assert row["results"]["reuse12"]["widths"] == [14] + [12] * 15
    print(label, "complete", flush=True)


def summarize(root, split, model="dino-wm"):
    out = root / split
    mw = split.startswith("mw_")
    manifest = split if mw else f"pusht_{split}"
    rows = load_run(out, root / "manifests" / f"{manifest}.json", False)
    assert len(rows) == (48 if mw else {"dev21": 21, "train185": 185, "fresh84": 84, "cut42": 42}.get(split, 96))
    for rank in range(int(rows[0]["shard"].split("/")[1])):
        assert (out / f"exit_{rank}").read_text().strip() == "0"
    assert all(r["split"] == split and r["model"] == model for r in rows)
    if split in ("main96", "train185"):
        filename = "inputs.jsonl" if split == "main96" else "train_inputs.jsonl"
        checked = [json.loads(line) for line in (root / filename).read_text().splitlines()]
        assert len(checked) == len(rows)
        for row, check in zip(rows, checked):
            for key in ("ep_id", "init_obs_sha256", "goal_obs_sha256"):
                assert row[key] == check[key], (row["ep_id"], key)
    arms = tuple(rows[0]["specs"])
    metrics = [compare(rows, a, b) for a in arms for b in arms if a != b]
    save(out / "pairs.json", metrics)
    return metrics


def shortlist(by_split):
    """Keep project eligibility separate from evidence against both branches."""
    ranked = []
    for arm in METHODS:
        pairs = [m for split in SPLITS for m in by_split[split] if m["arm"] == arm]
        base = [m for m in pairs if m["ref"] == "base"]
        others = [m for m in pairs if m["ref"] in REFERENCES]
        for split in SPLITS:
            refs = [m["ref"] for m in by_split[split] if m["arm"] == arm and m["n"] == 96]
            assert sorted(refs) == sorted({"base", *METHODS} - {arm})
        eligible = all(m["speedup"] >= 1.5 and m["ci_pp"][0] > -3 for m in base)
        strong = eligible and all(m["ci_pp"][0] > -3 and m["success"] >= m["ref_success"]
                                  for m in base + others)
        ranked.append(dict(method=arm, base_gate=eligible, preserves_branch_results=strong,
                           worst_median_speedup=min(m["speedup"] for m in base)))
    ranked.sort(key=lambda r: r["worst_median_speedup"], reverse=True)
    return dict(recommendation=next((r["method"] for r in ranked if r["preserves_branch_results"]), None),
                methods=ranked)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path, help="Contains manifests/ and verified main inputs.jsonl")
    parser.add_argument("--wait-idle", action="store_true")
    parser.add_argument("--audit-only", action="store_true")
    args = parser.parse_args()
    root = args.root.resolve()
    arms = ("base", *METHODS)
    if not args.audit_only:
        inputs = [root / "inputs.jsonl", *(root / f"manifests/pusht_{s}.json" for s in ("dev21", *SPLITS))]
        paths = [*inputs, *sorted((ROOT / "experiments").glob("*.py")), *sorted((ROOT / "research").glob("*/*.py"))]
        with (root / "study.sha256").open("x") as f:
            for path in paths:
                print(hashlib.sha256(path.read_bytes()).hexdigest(), path, file=f)
        dev = (*arms, "quick150", "quick3")
        run_stage(root, "smoke", "dev21", dev, args.wait_idle)
        run_stage(root, "dev21", "dev21", dev, args.wait_idle)
        summarize(root, "dev21")
    by_split = {}
    reference_specs = None
    for split in SPLITS:
        if not args.audit_only:
            run_stage(root, split, split, arms, args.wait_idle)
        with (root / split / "plans_0of1.jsonl").open() as f:
            row = json.loads(f.readline())
        assert tuple(row["specs"]) == arms
        signature = (row["specs"], row["model"], row["gpu"], row["torch"])
        if reference_specs is not None and signature != reference_specs:
            raise ValueError("Both validation manifests need the same methods and runtime")
        reference_specs = signature
        by_split[split] = summarize(root, split)
    result = shortlist(by_split)
    save(root / "selection.json", result)
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
