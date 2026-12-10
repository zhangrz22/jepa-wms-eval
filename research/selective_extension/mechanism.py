"""Measure elite recovery and normalized update error on the identical archived pools."""
import argparse
import json
from pathlib import Path
import numpy as np
import pandas as pd


def analyze(folder):
    rows=[]
    for file in sorted(folder.glob("*.npz")):
        with np.load(file) as data:
            for i in range(16):
                key=f"r{i:02d}"
                costs=data[key+"_exact"]
                elite=data[key+"_elite"]
                actions=data[key+"_actions"].transpose(1,0,2).reshape(len(costs),-1)
                scale=np.maximum(actions.std(axis=0),.01)
                actions=(actions-actions.mean(axis=0))/scale
                for d in (2,3):
                    prefix_cost = data[f"{key}_d{d}"]
                    prefix_rank = np.argsort(prefix_cost, kind="stable").argsort()+1
                    for method in ("short","impact","direction","random"):
                        ix=data[f"{key}_d{d}_{method}"]
                        kept=ix[np.argsort(costs[ix])[:10]]
                        error=(actions[kept].mean(0)-actions[elite].mean(0))**2
                        std_error=(actions[kept].std(0)-actions[elite].std(0))**2
                        rows.append(dict(task=int(file.stem),round=i+1,depth=d,method=method,
                                         recall=len(set(kept)&set(elite))/10,
                                         missed_best=int(elite[0] not in ix),
                                         best_prefix_percentile=prefix_rank[elite[0]]/len(costs),
                                         missed_top3=int((~np.isin(elite[:3],ix)).sum()),
                                         mean_rmse=error.mean()**.5,std_rmse=std_error.mean()**.5))
    df=pd.DataFrame(rows)
    df.to_csv(folder.parent/"mechanism_pools.csv",index=False)
    metrics = ["recall", "missed_best", "mean_rmse", "std_rmse"]
    by_task = df.groupby(["depth", "method", "task"])[metrics].mean()
    comparisons = []
    for depth in (2, 3):
        impact = by_task.loc[depth, "impact"]
        draws = np.random.default_rng(78122).integers(len(impact), size=(10000, len(impact)))
        for control in ("short", "random", "direction"):
            difference = impact - by_task.loc[depth, control]
            for metric in metrics:
                values = difference[metric].to_numpy()
                lo, hi = np.quantile(values[draws].mean(1), [.025, .975])
                comparisons.append(dict(depth=depth, control=control, metric=metric,
                                        difference=values.mean(), lower=lo, upper=hi))
    pd.DataFrame(comparisons).to_csv(folder.parent/"mechanism_contrasts.csv", index=False)
    paired = []
    for (task, depth, method), pools in df.groupby(["task", "depth", "method"]):
        label = f"{method}-{depth}-50"
        path = folder.parent / label / f"{task}.json"
        if not path.exists():
            continue
        reference = json.loads((folder.parent/"reuse12"/f"{task}.json").read_text())
        policy = json.loads(path.read_text())
        assert reference["task"] == policy["task"]
        paired.append(dict(task=task, depth=depth, method=method,
                           baseline_success=reference["success"], policy_success=policy["success"],
                           success_change=int(policy["success"])-int(reference["success"]),
                           recall=pools.recall.mean(), missed_best_rounds=int(pools.missed_best.sum()),
                           mean_rmse=pools.mean_rmse.mean(), std_rmse=pools.std_rmse.mean()))
    pd.DataFrame(paired).to_csv(folder.parent/"mechanism_tasks.csv",index=False)
    print(df.groupby(["depth","method"])[["recall","missed_best","mean_rmse","std_rmse"]].mean())


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("folder",type=Path)
    analyze(p.parse_args().folder)
