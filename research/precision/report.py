"""Audit paired tasks and calculate trajectory-clustered outcome intervals."""
import argparse
import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent/"cem_interventions"))
from validation_stats import compare


def analyze(root,validation):
    if validation:
        manifest=json.loads((HERE.parent/"pusht_recovery/validation.json").read_text())["tasks"]
        methods=json.loads((root/"advance.json").read_text())
        out=root/"validation"
    else:
        manifest=json.loads((HERE.parent/"cem_interventions/tasks.json").read_text())
        methods=["cache","fp16","rerank"]
        out=root
    rows=[]
    for t in manifest:
        i=t["task_id"]
        def read(method):
            return json.loads((out/method/f"{i}.json").read_text())
        base=read("fixed16")
        archive=root.parent/"search_variants"
        if validation:
            archive=archive/"validation"
        archive=archive/"fixed16"/f"{i}.json"
        if archive.exists():
            old=json.loads(archive.read_text())
            assert old["action"]==base["action"] and old["gpu"]==base["gpu"] and old["success"]==base["success"]
        for k in ("planning_seed","environment_seed"):
            assert t[k]==base[k]
        for method in ["fixed16",*methods]:
            rec=read(method)
            for k in ("initial","goal","gpu","environment_seed","planning_seed"):
                assert rec[k]==base[k],(i,k)
            assert rec["steps"]==6*{"cache":3024,"fp16":3069,"fixed16":3069,"rerank":3389}[method]
            rows.append(dict(task=i,group=t["trajectory_id"],method=method,
                        success=int(rec["success"]),seconds=rec["seconds"],
                        speed=base["seconds"]/rec["seconds"],identical=rec["action"]==base["action"]))
    df=pd.DataFrame(rows);df.to_csv(out/"paired.csv",index=False)
    summary=df.groupby("method").agg(wins=("success","sum"),p50=("seconds","median"),p95=("seconds",lambda s:s.quantile(.95)),
                speed=("speed","median"), identical=("identical","sum"))
    pairs=[(m,"fixed16") for m in methods]
    if {"fp16","rerank"}<=set(methods):pairs.append(("rerank","fp16"))
    rr=[]
    for a,b in pairs:
        res=compare(df,a,b)
        aa=df[df.method==a].set_index("task");bb=df[df.method==b].set_index("task")
        groups=[g.index.to_numpy() for _,g in aa.groupby("group")]
        rng=np.random.default_rng(12431)
        ratios=(bb.seconds/aa.seconds).to_numpy()
        sims=[np.median(ratios[np.concatenate([groups[g] for g in draw])]) for draw in rng.integers(len(groups),size=(5000,len(groups)))]
        res["speed_lo"],res["speed_hi"]=np.quantile(sims,[.025,.975])
        res["passes"]=(res["lo"]>-.03 and res["speedup"]>=1.15 and res["hi"]>res["lo"])
        rr.append(res)
    summary.to_csv(out/"summary.csv");pd.DataFrame(rr).drop(columns="noninferior").to_csv(out/"contrasts.csv",index=False)
    if not validation:
        passed=any(summary.speed[m]>=1.15 and summary.wins[m]>=summary.wins.fixed16-2 for m in ("fp16","rerank"))
        choices=["fp16","rerank"] if passed else []
        if summary.speed.cache>=1.05 and summary.identical.cache==len(manifest):choices.append("cache")
        (root/"advance.json").write_text(json.dumps(choices))
    print(summary)


if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("root",type=Path);p.add_argument("--validation",action="store_true")
    a=p.parse_args();analyze(a.root,a.validation)
