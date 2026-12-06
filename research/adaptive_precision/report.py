"""Paired action, timing and common-prefix elite audits."""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

HERE=Path(__file__).resolve().parent
METHODS=("fixed16","rerank","top10","top12","gap")


def report(root):
    methods=list(METHODS)
    if len(list((root/"validation/relative").glob("*.json")))==96:
        methods.append("relative")
    tasks=json.loads((HERE/"tasks.json").read_text())
    rows=[]
    for t in tasks:
        i=t["task_id"]
        def read(method):
            return json.loads((root/"validation"/method/f"{i}.json").read_text())
        ref=read("fixed16")
        control=read("rerank")
        for method in methods:
            r=read(method)
            assert r["task"]==i and r["method"]==method and r["rounds"]==16
            assert all(r[k]==t[k] for k in ("planning_seed","environment_seed"))
            assert all(r[k]==ref[k] for k in ("initial","goal","gpu"))
            paired=unordered=ordered=missed=0
            for a,b in zip(ref["orders"],r["orders"],strict=True):
                paired+=1
                missed+=len(set(a)-set(b))
                unordered+=int(set(a)==set(b))
                ordered+=int(a==b)
                if a!=b:break
            same=r["action"]==ref["action"]
            if same:assert r["final"]==ref["final"] and r["success"]==ref["success"]
            rows.append(dict(task=i,group=t["trajectory_id"],method=method,seconds=r["seconds"],
                       speed=control["seconds"]/r["seconds"],same=int(same),win=int(r["success"]),
                       gain=int(r["success"] and not ref["success"]),loss=int(ref["success"] and not r["success"]),
                       exact=sum(r["widths"]),skipped=r["widths"].count(0),paired=paired,
                       same_set=unordered,same_order=ordered,missed=missed,
                       first_divergence=(paired if ordered!=16 else 0)))
    df=pd.DataFrame(rows);df.to_csv(root/"paired.csv",index=False)
    summaries=[]; rng=np.random.default_rng(89203)
    for method,g in df.groupby("method"):
        groups=[x.index.to_numpy() for _,x in g.reset_index(drop=True).groupby("group")]
        speed=g.speed.to_numpy()
        draws=[np.median(speed[np.concatenate([groups[i] for i in ix])]) for ix in rng.integers(len(groups),size=(10000,len(groups)))]
        lo,hi=np.quantile(draws,[.025,.975])
        summaries.append(dict(method=method,n=len(g),wins=g.win.sum(),gain=g.gain.sum(),loss=g.loss.sum(),
            identical=g.same.sum(),p50=g.seconds.median(),p95=g.seconds.quantile(.95),speed=g.speed.median(),
            speed_lo=lo,speed_hi=hi,mean_rescored_per_round=g.exact.mean()/16,
            skipped=g.skipped.sum(),compared=g.paired.sum(),same_set=g.same_set.sum(),
            ordered=g.same_order.sum(),missed=g.missed.sum()))
    result=pd.DataFrame(summaries);result.to_csv(root/"summary.csv",index=False)
    print(result.to_string(index=False))


if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("root",type=Path);report(p.parse_args().root)
