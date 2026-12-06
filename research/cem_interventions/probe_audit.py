"""Retrospective measurement of what the two-half probe can predict on dense reference pools."""
import argparse
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.stats import spearmanr

def audit(captures,output):
    rows=[]
    for taskdir in sorted(captures.glob("task_*")):
        i=int(taskdir.name.split("_")[-1])
        d=np.load(taskdir/"pools.npz")
        rng=np.random.default_rng(115000+i)
        for j,(pool,y) in enumerate(zip(d["actions"],d["costs"])):
            idx=rng.permutation(300)[:60]
            a=idx[:30][np.argsort(y[idx[:30]])[:3]]
            b=idx[30:][np.argsort(y[idx[30:]])[:3]]
            elite=idx[np.argsort(y[idx])[:10]]
            full=np.argsort(y)[:10]
            mu=pool[elite].mean(0); delta=mu-pool[full].mean(0)
            scale=pool.std(0,ddof=1).clip(1e-6)
            rows.append(dict(task=i,round=j+1,
               probe=float(np.mean(((pool[a].mean(0)-pool[b].mean(0))/scale)**2)**.5),
               update_rms=float((delta**2).mean()**.5),normalized_rms=float(((delta/scale)**2).mean()**.5),
               regret=float(y[elite].mean()-y[full].mean()),top10=len(set(elite)&set(full))/10))
    raw=pd.DataFrame(rows)
    raw.to_csv(output/"historical_probe.csv",index=False)
    out=[]
    for i,g in raw.groupby("task"):
        sig=g.probe.to_numpy()
        force=10;selected=[]
        for j,signal in enumerate(sig):
            apply=j<29 and force>0 and (signal>.85 or force>=29-j)
            if apply:force-=1
            selected.append(apply)
        for k in ["update_rms","normalized_rms","regret"]:
            vals=g[k].to_numpy()
            out.append(dict(task=i,label=k,spearman=spearmanr(sig,vals).statistic,front_mass=vals[:10].sum()/vals.sum(),
                adaptive_mass=vals[selected].sum()/vals.sum(),oracle_mass=np.sort(vals)[-10:].sum()/vals.sum(),
                num_full_first10=sum(selected[:10])))
    summary=pd.DataFrame(out)
    summary.to_csv(output/"probe_task_metrics.csv",index=False)
    print(summary.groupby("label").median(numeric_only=True).to_string())
if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("captures",type=Path);p.add_argument("output",type=Path)
    a=p.parse_args();audit(a.captures,a.output)
