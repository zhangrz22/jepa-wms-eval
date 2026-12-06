"""Task-paired estimates on disjoint diagnostic and held-out candidate pairs."""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd


def analyze(out):
    files = sorted(out.glob("task_*.csv"))
    assert len(files) == 24
    data = pd.concat([pd.read_csv(p) for p in files])
    assert len(data) == 24*4*16*8 and not data.isna().any().any()
    estimates = []
    for (task, rnd), frame in data.groupby(["task", "round"]):
        order = frame.sort_values(["pair","band","side"])
        costs, errors, wins = (order[k].to_numpy().reshape(16,4,2) for k in ("cost","error","success"))
        flip = costs[:,1:,0] > costs[:,1:,1]
        band = np.argmax(flip[:8].mean(0))
        test = flip[8:]
        for j in range(8,16):
            base = costs[j,0].argmin()
            choice = costs[j,[0,band+1]].argmin()
            v, s = [0,band+1][choice//2], choice%2
            model_delta = costs[j,band+1] - costs[j,0]
            physical_delta = errors[j,band+1] - errors[j,0]
            estimates.append(dict(task=task,round=rnd,pair=j,chosen_band=band,
                                  adaptive_flip=float(test[j-8,band]),low_flip=float(test[j-8,0]),
                                  random_flip=test[j-8].mean(),error_reduction=errors[j,0,base]-errors[j,v,s],
                                  sign_agreement=np.mean(np.sign(model_delta)==np.sign(physical_delta)),
                                  fixed_low_error_reduction=errors[j,0,base]-errors[j,:2].ravel()[costs[j,:2].argmin()],
                                  parent_success=wins[j,0,base],selected_success=wins[j,v,s],
                                  hybrid_selected=int(v!=0),mid_flip=float(test[j-8,1]),high_flip=float(test[j-8,2])))
    rows = pd.DataFrame(estimates)
    rows["over_low"] = rows.adaptive_flip-rows.low_flip
    rows["over_random"] = rows.adaptive_flip-rows.random_flip
    rows["success_delta"] = rows.selected_success-rows.parent_success
    rows.to_csv(out/"heldout.csv",index=False)
    stats = rows.drop(columns=["round","pair","chosen_band"]).groupby("task").mean()
    rng = np.random.default_rng(7931)
    ix = rng.integers(0,len(stats),(50000,len(stats)))
    result = []
    for k in stats.columns:
        vals = stats[k].to_numpy()
        lo, hi = np.quantile(vals[ix].mean(1),[.025,.975])
        result.append(dict(metric=k,mean=vals.mean(),lo=lo,hi=hi))
    print(rows.drop_duplicates(["task","round"]).chosen_band.value_counts())
    summary = pd.DataFrame(result).set_index("metric")
    summary.to_csv(out/"summary.csv")
    print(summary)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("output",type=Path)
    analyze(p.parse_args().output)
