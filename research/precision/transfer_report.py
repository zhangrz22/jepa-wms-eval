import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd


def report(out,refs):
    rows=[]
    for combo in ("pt","jepa","maze"):
        for i in range(42):
            read=lambda folder:json.loads((folder/combo/f"{i}.json").read_text())
            a,b=read(out),read(refs)
            assert a["method"]=="rerank" and b["method"]=="fixed16"
            assert all(a[k]==b[k] for k in ("task","gpu","initial","goal"))
            rows.append(dict(combo=combo,task=i,identical=a["action"]==b["action"],success=a["success"],
                             base=b["success"],seconds=a["seconds"],base_seconds=b["seconds"],
                             speed=b["seconds"]/a["seconds"],terminal_diff=np.max(np.abs(np.array(a["final"])-b["final"]))))
    df=pd.DataFrame(rows)
    df.to_csv(out/"paired.csv",index=False)
    df.groupby("combo").agg(matches=("identical","sum"),wins=("success","sum"),base_wins=("base","sum"),
        p50=("seconds","median"),p95=("seconds",lambda x:x.quantile(.95)),ref_p50=("base_seconds","median"),
        speed=("speed","median"),maximum_terminal_diff=("terminal_diff","max")).to_csv(out/"summary.csv")


if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("out",type=Path);p.add_argument("refs",type=Path)
    a=p.parse_args();report(a.out,a.refs)
