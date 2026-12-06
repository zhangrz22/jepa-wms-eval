"""Audit the comparison and report estimation uncertainty at the task level."""
import argparse
import json
from pathlib import Path
import numpy as np
import pandas as pd
from study import SETS,ARMS,WINDOWS

def interval(x):
    x=np.asarray(x)
    rng=np.random.default_rng(20261209)
    b=x[rng.integers(0,len(x),(50000,len(x)))].mean(1)
    return [float(v) for v in np.quantile(b,[.025,.975])]

def analyze(root):
    rows=[];traces=[]; contrasts=[]; summaries=[];adaptive_records=[]
    for label in SETS:
        n=20 if label=="pt" else 10
        names=ARMS+(WINDOWS if label=="pt" else [])
        for i in range(n):
            def paths(m):
                b=root/label/m
                return json.loads((b/f"{i}.json").read_text()),np.load(b/f"{i}.npy")
            ref,full=paths("dense")
            for name in names:
                d,means=paths(name)
                for k in ("gpu","initial_hash","goal_hash","goal","planning_seed","environment_seed"):
                    assert d[k]==ref[k],(label,i,name,k)
                assert np.isfinite(means).all() and means.shape==full.shape
                if name.startswith("window"):
                    start=int(name.split("_")[1])-1
                    np.testing.assert_array_equal(full[:start],means[:start])
                    assert d["counts"][start:start+5]==[60]*5
                    assert d["elites"][start:start+5]==[2 if name.endswith("ratio") else 10]*5
                if name=="early":np.testing.assert_array_equal(full[:10],means[:10])
                nquery=sum(d["counts"])
                assert nquery==(9000 if name=="dense" else 7800 if name.startswith("window_") else 4200)
                delta=np.asarray(d["goal"])-np.asarray(d["final"])
                pos=float(np.linalg.norm(delta[:2 if label=="maze" else 4]))
                rows.append(dict(combo=label,task=i,method=name,success=int(d["success"]),error=pos,
                            seconds=d["seconds"],speedup=ref["seconds"]/d["seconds"],queries=nquery,
                            gpu=d["gpu"],trajectory=d["trajectory"],environment_seed=d["environment_seed"]))
                for idx in range(30):
                    traces.append(dict(combo=label,task=i,method=name,round=idx+1,queries=d["counts"][idx],
                                elites=d["elites"][idx],action_rms=float(np.mean((means[idx]-full[idx])**2)**.5)))
                if name=="adaptive":
                    adaptive_records.append(dict(combo=label,task=i,early_full=sum(k==300 for k in d["counts"][:10]),
                        full_rounds=[j+1 for j,k in enumerate(d["counts"]) if k==300]))
        frame=pd.DataFrame([r for r in rows if r["combo"]==label])
        for m,g in frame.groupby("method"):
            summaries.append(dict(combo=label,method=m,successes=int(g.success.sum()),n=n,
                      p50=g.seconds.median(),p95=g.seconds.quantile(.95),speedup=g.speedup.median(),
                      median_position_error=g.error.median()))
        pairs=[("early","late"),("early","uniform"),("early","dense"),("adaptive","early"),("icem","early")]
        if label=="pt":
            pairs += [(m,"dense") for m in WINDOWS]+[("window_1","window_21"),("window_1_ratio","window_21_ratio"),
                                 ("window_1_ratio","window_1"),("window_21_ratio","window_21")]
        piv=frame.pivot(index="task",columns="method",values="success")
        err=frame.pivot(index="task",columns="method",values="error")
        for a,b in pairs:
            dif=piv[a]-piv[b];dis=err[a]-err[b]
            contrasts.append(dict(combo=label,a=a,b=b,delta=dif.mean(),gains=int((dif>0).sum()),
                losses=int((dif<0).sum()),lo=interval(dif)[0],hi=interval(dif)[1],error_delta=dis.mean(),
                error_lo=interval(dis)[0],error_hi=interval(dis)[1],degenerate=int(dif.nunique()==1)))
    for name,data in [("paired",rows),("mean_drift",traces),("summary",summaries),("contrasts",contrasts),("adaptive_rounds",adaptive_records)]:
        pd.DataFrame(data).to_csv(root/f"{name}.csv",index=False)
    print(pd.DataFrame(summaries).to_string(index=False))
if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("output",type=Path);analyze(p.parse_args().output)
