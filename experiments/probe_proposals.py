"""First-round proposal coverage on recorded Push-T actions. No model or success metric."""
import argparse
import hashlib
import json
import os
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch

from compare_plans import specs_for
from app.plan_common.datasets.pusht_dset import PushTDataset
from experiments.hybrid_planner import HybridCEMAdamPlanner


ROOT = Path(__file__).resolve().parents[1]
TASKS = ROOT / "research/cem_interventions/tasks.json"


def measure(task, actions, specs):
    start = task["offset"]
    target = actions[task["trajectory_id"], start:start+30].reshape(6, 1, 10)
    seed = task["planning_seed"]
    generator = torch.Generator()
    errors = {}
    for arm in ("quick3", "quick150", "corr5", "spectral300", "spectral150"):
        cfg = specs[arm]
        width = cfg.get("cem_samples", 300)
        planner = HybridCEMAdamPlanner(unroll=None, exp_cfg=cfg, horizon=6, action_dim=10,
                                       local_generator=generator)
        trials = []
        for i in range(32):
            generator.manual_seed(seed + 100000 * i)
            pool = planner._cem_noise(6, width, "cpu")
            pool[:, 0] = 0  # slot zero is the incoming mean
            rms = (pool - target).square().mean((0, 2)).sqrt()
            trials.append(float(rms.min()))
        errors[arm] = trials
    return dict(task=task, nearest_rms=errors)


def summarize(rows):
    medians = {arm: np.median([r["nearest_rms"][arm] for r in rows], axis=1)
               for arm in rows[0]["nearest_rms"]}
    results = {}
    for name in medians:
        ref = medians["quick3" if name in ("spectral300", "quick3") else "quick150"]
        err = medians[name]
        results[name] = dict(median=float(np.median(err)), lower=int((err < ref).sum()),
                             tied=int((err == ref).sum()), higher=int((err > ref).sum()))
    return results


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--first", action="store_true", help="Only run the first training task")
    args = parser.parse_args()
    torch.set_num_threads(1)
    tasks = json.loads(TASKS.read_bytes())
    assert len(tasks) == len({t["trajectory_id"] for t in tasks}) == 20
    if args.first:
        tasks = tasks[:1]
    dset = PushTDataset(data_path=Path(os.environ["JEPAWM_DSET"]) / "pusht_noise/train")
    specs = specs_for(SimpleNamespace(action_ratio=5), "dino-wm")
    rows = []
    for task in tasks:
        assert task["offset"] + 31 <= dset.get_seq_length(task["trajectory_id"])
        rows.append(measure(task, dset.actions, specs))
    result = dict(task_sha256=hashlib.sha256(TASKS.read_bytes()).hexdigest(),
                  torch=torch.__version__, summary=summarize(rows), rows=rows)
    with args.out.open("x") as f:
        json.dump(result, f, allow_nan=False)
    print(len(rows), result["summary"])


if __name__ == "__main__":
    main()
