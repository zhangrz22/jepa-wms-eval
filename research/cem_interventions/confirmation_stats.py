"""Compare the unchanged iCEM policy with the archived paired 96-task reference."""
import argparse
import json
from pathlib import Path

import pandas as pd

from study import HERE
from validation_stats import compare


def analyze(root, archive):
    tasks = json.loads((HERE.parent / "pusht_recovery" / "validation.json").read_text())["tasks"]
    rows = []
    white_done = all((root / "pt" / "icem_white" / f"{t['task_id']}.json").exists() for t in tasks)
    for t in tasks:
        i = t["task_id"]
        record = json.loads((root / "pt" / "icem" / f"{i}.json").read_text())
        assert record["method"] == "icem" and sum(record["counts"]) == 4200
        assert len(record["counts"]) == 30
        for method in ("dense", "early_random"):
            ref = json.loads((archive / method / f"task_{i:04d}" / "result.json").read_text())
            assert all(ref[k] == t[k] for k in t)
            assert ref["gpu"]["uuid"] == record["gpu"]
            for key, new_key in [("initial_frame_sha256", "initial_hash"), ("goal_frame_sha256", "goal_hash"),
                                 ("environment_seed", "environment_seed"), ("planning_seed", "planning_seed")]:
                assert ref[key] == record[new_key], (i, key)
            rows.append(dict(task=i, group=t["trajectory_id"], method=method,
                             success=int(ref["success"]), seconds=ref["decision_seconds"]))
        rows.append(dict(task=i, group=t["trajectory_id"], method="icem",
                         success=int(record["success"]), seconds=record["seconds"]))
        if white_done:
            white = json.loads((root / "pt" / "icem_white" / f"{i}.json").read_text())
            assert white["method"] == "icem_white"
            for key in ("counts", "elites", "gpu", "initial_hash", "goal_hash", "goal", "environment_seed", "planning_seed"):
                assert white[key] == record[key], (i, key)
            rows.append(dict(task=i, group=t["trajectory_id"], method="icem_white",
                             success=int(white["success"]), seconds=white["seconds"]))
    df = pd.DataFrame(rows)
    df.to_csv(root / "paired.csv", index=False)
    df.groupby("method").agg(success=("success", "sum"), n=("success", "size"),
                             p50=("seconds", "median"), p95=("seconds", lambda s: s.quantile(.95))).to_csv(root / "summary.csv")
    controls = ["dense", "early_random"] + (["icem_white"] if white_done else [])
    pd.DataFrame([compare(df, "icem", b) for b in controls]).to_csv(root / "contrasts.csv", index=False)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("root", type=Path)
    parser.add_argument("archive", type=Path)
    args = parser.parse_args()
    analyze(args.root, args.archive)
