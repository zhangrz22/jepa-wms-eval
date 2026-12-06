"""Paired 96-task validation against archived dense and colored iCEM decisions."""
import argparse
import json
from pathlib import Path
import sys

import pandas as pd

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent/"cem_interventions"))
from validation_stats import compare


def main(root, historical, dense, supplement=False):
    choices=json.loads((root/"advance.json").read_text())
    if supplement:
        choices+=json.loads((root/"supplement.json").read_text())
    tasks=json.loads((HERE.parent/"pusht_recovery/validation.json").read_text())["tasks"]
    rows=[]
    for t in tasks:
        i=t["task_id"]
        base=json.loads((historical/"pt/icem"/f"{i}.json").read_text())
        full=json.loads((dense/"dense"/f"task_{i:04}"/"result.json").read_text())
        assert full["gpu"]["uuid"]==base["gpu"]
        assert full["initial_frame_sha256"]==base["initial_hash"] and full["goal_frame_sha256"]==base["goal_hash"]
        for k in ("planning_seed","environment_seed"):
            assert t[k]==base[k]==full[k]
        def add(name,success,seconds):
            rows.append(dict(task=i,group=t["trajectory_id"],method=name,success=int(success),seconds=seconds))
        add("icem",base["success"],base["seconds"])
        add("dense",full["success"],full["decision_seconds"])
        for m in choices:
            r=json.loads((root/"validation"/m/f"{i}.json").read_text())
            assert r["gpu"]==base["gpu"] and r["initial"]==base["initial_hash"] and r["goal"]==base["goal_hash"]
            assert all(r[k]==base[k] for k in ("planning_seed","environment_seed"))
            add(m,r["success"],r["seconds"])
    df=pd.DataFrame(rows)
    dest=root/"validation"
    df.to_csv(dest/"paired.csv",index=False)
    summary=df.groupby("method").agg(wins=("success","sum"),p50=("seconds","median"),
                      p95=("seconds",lambda s:s.quantile(.95)))
    pairs=[(a,b) for a in choices for b in ("icem","dense")]
    if supplement:
        pairs.extend([("spectrum","reverse"),("spectrum16","fixed16"),("spectrum16","spectrum"),
                      ("uniform_work","fixed16"),("fixed16","spectrum")])
    contrasts=pd.DataFrame([compare(df,a,b) for a,b in pairs])
    contrasts["passes"]=((contrasts.lo>-.03)&(contrasts.speedup>=contrasts.b.map({"icem":1.15,"dense":1.5}))&
                        (contrasts.hi>contrasts.lo))
    contrasts=contrasts.drop(columns="noninferior")
    summary.to_csv(dest/"summary.csv");contrasts.to_csv(dest/"contrasts.csv",index=False)
    print(summary,contrasts)


if __name__=="__main__":
    p=argparse.ArgumentParser()
    for k in ("root","historical","dense"):p.add_argument(k,type=Path)
    p.add_argument("--supplement",action="store_true")
    a=p.parse_args();main(a.root,a.historical,a.dense,a.supplement)
