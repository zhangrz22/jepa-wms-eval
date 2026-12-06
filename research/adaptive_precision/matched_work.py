"""Prepare donor widths or report paired outcomes on the two fixed validation banks."""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

HERE=Path(__file__).resolve().parent
METHODS=("gap","top14","borrowed")
BANKS=("validation","replication")


def read(folder,task):
    return json.loads((folder/f"{task}.json").read_text())


def prepare(root,archive):
    root.mkdir(parents=True,exist_ok=True)
    for bank in BANKS:
        (root/bank).mkdir(exist_ok=True)
        rule=json.loads((archive/"rule.json").read_text())
        rule["donor_widths"]=[read(archive/bank/"gap",(i+1)%96)["widths"] for i in range(96)]
        (root/f"{bank}.json").write_text(json.dumps(rule))
    (root/"arms.json").write_text(json.dumps(METHODS))


def summarize(root,archive,previous):
    rows=[]
    for bank in BANKS:
        tasks=(json.loads((HERE/"tasks.json").read_text()) if bank=="validation" else
               json.loads((HERE.parent/"pusht_recovery/validation.json").read_text())["tasks"])
        history=archive/bank
        for t in tasks:
            i=t["task_id"]
            ref=read(history/"fixed16" if bank=="validation" else previous/"fixed16",i)
            ref_order=(ref if bank=="validation" else read(history/"rerank",i))["orders"]
            gap=read(root/bank/"gap",i)
            old_gap=read(history/"gap",i)
            assert old_gap["action"]==gap["action"] and old_gap["orders"]==gap["orders"]
            for name in METHODS:
                d=read(root/bank/name,i)
                assert all(d[k]==ref[k] for k in ("task","gpu","initial","goal","environment_seed","planning_seed"))
                assert d["rounds"]==16 and d["steps"]==6*(3069+sum(d["widths"]))
                if name=="borrowed":
                    assert d["widths"]==read(history/"gap",(i+1)%96)["widths"]
                if name=="top14":assert d["widths"]==[14]*16
                first=next((j for j,(a,b) in enumerate(zip(d["orders"],ref_order,strict=True),1) if a!=b),0)
                same=ref["action"]==d["action"]
                if same:assert d["final"]==ref["final"] and d["success"]==ref["success"]
                rows.append(dict(bank=bank,method=name,task=i,trajectory=t["trajectory_id"],
                        identical=int(same),identical_order=int(first==0),first_error_round=first,
                        wins=int(d["success"]),gain=int(d["success"] and not ref["success"]),
                        loss=int(ref["success"] and not d["success"]),rescored=sum(d["widths"]),
                        seconds=d["seconds"],speed_vs_gap=gap["seconds"]/d["seconds"]))
    df=pd.DataFrame(rows)
    df.to_csv(root/"paired.csv",index=False)
    summary=df.groupby(["bank","method"]).agg(actions=("identical","sum"),searches=("identical_order","sum"),
            wins=("wins","sum"),gains=("gain","sum"),losses=("loss","sum"),rescored=("rescored","sum"),
            p50=("seconds","median"),p95=("seconds",lambda x:x.quantile(.95)),speed_vs_gap=("speed_vs_gap","median"))
    summary.to_csv(root/"summary.csv")
    print(summary.to_string())


def transfer(root,log_root):
    rows=[]
    for combo in ("pt","jepa","maze"):
        for i in range(42):
            ref=read(log_root/"search_variants/transfer"/combo,i)
            control=read(log_root/"precision/transfer"/combo,i)
            gap=read(root/"transfer/gap"/combo,i)
            for method in ("gap","top14"):
                d=read(root/"transfer"/method/combo,i)
                assert all(d[k]==ref[k]==control[k] for k in ("task","initial","goal","gpu"))
                same=d["action"]==ref["action"]
                if same:assert d["final"]==ref["final"] and d["success"]==ref["success"]
                rows.append(dict(combo=combo,task=i,method=method,identical=int(same),
                    wins=d["success"],ref_wins=ref["success"],gain=int(d["success"] and not ref["success"]),
                    loss=int(ref["success"] and not d["success"]),width=np.mean(d["widths"]),
                    seconds=d["seconds"],speed_vs_gap=gap["seconds"]/d["seconds"],
                    speed_vs_top20=control["seconds"]/d["seconds"]))
    df=pd.DataFrame(rows)
    df.to_csv(root/"transfer/paired.csv",index=False)
    summary=df.groupby(["combo","method"]).agg(actions=("identical","sum"),wins=("wins","sum"),
            original=("ref_wins","sum"),gains=("gain","sum"),losses=("loss","sum"),
            width=("width","mean"),p50=("seconds","median"),p95=("seconds",lambda x:x.quantile(.95)),
            speed_vs_gap=("speed_vs_gap","median"),speed_vs_top20=("speed_vs_top20","median"))
    summary.to_csv(root/"transfer/summary.csv")
    print(summary.to_string())


if __name__=="__main__":
    p=argparse.ArgumentParser()
    for k in ("root","archive","previous"):p.add_argument(k,type=Path)
    p.add_argument("--prepare",action="store_true")
    p.add_argument("--transfer-log-root",type=Path)
    a=p.parse_args()
    if a.prepare:prepare(a.root,a.archive)
    elif a.transfer_log_root:transfer(a.root,a.transfer_log_root)
    else:summarize(a.root,a.archive,a.previous)
