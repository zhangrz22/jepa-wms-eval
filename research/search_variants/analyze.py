import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

METHODS=("icem","exchange","diverge","random_depth","stop","fixed16","matched","scheduled","reverse","spectrum",
         "uniform_work","stop_round_only")


def main(out):
    rows=[]
    for i in range(20):
        ref=json.loads((out/"icem"/f"{i}.json").read_text())
        for method in METHODS:
            row=json.loads((out/method/f"{i}.json").read_text())
            assert row["method"]==method and row["task"]==i
            assert all(ref[k]==row[k] for k in ("initial","goal","gpu"))
            rows.append({**row,"speed":ref["seconds"]/row["seconds"]})
    data=pd.DataFrame(rows)
    data.to_csv(out/"paired.csv",index=False)
    summary=data.groupby("method").agg(wins=("success","sum"),p50=("seconds","median"),
               p95=("seconds",lambda s:s.quantile(.95)),speed=("speed","median"),
               mean_steps=("steps","mean"),rounds=("rounds","mean"))
    summary.to_csv(out/"summary.csv")
    contrasts=[]
    pivot=data.pivot(index="task",columns="method",values="success").astype(int)
    idx=np.random.default_rng(89101).integers(0,20,(50000,20))
    pairs=[(m,"icem") for m in METHODS[1:]]+[
        ("diverge","random_depth"),("diverge","uniform_work"),("stop","matched"),("stop","stop_round_only"),
        ("stop","fixed16"),("spectrum","scheduled"),("scheduled","reverse")]
    for a,b in pairs:
        delta=(pivot[a]-pivot[b]).to_numpy()
        lo,hi=np.quantile(delta[idx].mean(1),[.025,.975])
        contrasts.append(dict(a=a,b=b,delta=delta.mean(),gain=(delta>0).sum(),loss=(delta<0).sum(),lo=lo,hi=hi))
    pd.DataFrame(contrasts).to_csv(out/"contrasts.csv",index=False)
    wins=summary.wins
    choices=[]
    for arm,controls in {"exchange":["icem"],"diverge":["random_depth","uniform_work"],"stop":["matched"]}.items():
        if wins[arm]>wins.icem and summary.speed[arm]>1 and all(wins[arm]>wins[c] for c in controls):
            choices.append(arm)
    if wins.spectrum>max(wins.icem,wins.scheduled) and summary.p50.spectrum<=1.05*summary.p50.icem:
        choices.append("spectrum")
    eligible=summary.loc[["diverge","random_depth","stop","fixed16","uniform_work","scheduled","reverse","spectrum","exchange"]]
    eligible=eligible[(eligible.speed>=1.15)&(eligible.wins>=wins.icem)].sort_values(["wins","speed"],ascending=False)
    if len(eligible):
        choices.append(eligible.index[0])
    (out/"advance.json").write_text(json.dumps(sorted(set(choices))))
    print(summary)
    print("advance",choices)


if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("out",type=Path)
    main(p.parse_args().out)
