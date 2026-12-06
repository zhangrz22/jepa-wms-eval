import argparse
import json
from pathlib import Path

import pandas as pd


def report(root,reference):
    arms=json.loads((root/"replication_arms.json").read_text())
    rows=[]
    for i in range(96):
        def read(folder):
            return json.loads((folder/f"{i}.json").read_text())
        ref=read(reference/"fixed16")
        control=read(root/"replication/rerank")
        for m in arms:
            data=read(root/"replication"/m)
            assert all(ref[k]==data[k] for k in ("initial","goal","gpu","planning_seed","environment_seed"))
            same=ref["action"]==data["action"]
            if same:assert ref["final"]==data["final"] and ref["success"]==data["success"]
            paired=equal=0
            for left,right in zip(data["orders"],control["orders"],strict=True):
                paired+=1
                if left!=right:break
                equal+=1
            rows.append(dict(compared=paired,ordered=equal,task=i,method=m,same=same,success=data["success"],ref_win=ref["success"],
                             seconds=data["seconds"],speed=control["seconds"]/data["seconds"]))
    df=pd.DataFrame(rows);df.to_csv(root/"replication/paired.csv",index=False)
    df.groupby("method").agg(matches=("same","sum"),wins=("success","sum"),base_wins=("ref_win","sum"),
        p50=("seconds","median"),p95=("seconds",lambda x:x.quantile(.95)),speed=("speed","median"),compared=("compared","sum"),ordered=("ordered","sum")).to_csv(root/"replication/summary.csv")


if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("root",type=Path);p.add_argument("reference",type=Path)
    a=p.parse_args();report(a.root,a.reference)
