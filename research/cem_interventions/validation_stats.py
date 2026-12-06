"""Paired inference for the locked 42-task study; trajectories are the resampling units."""
import argparse,json
from pathlib import Path
import numpy as np
import pandas as pd
from study import HERE,SETS

def compare(df, a, b):
    aa=df[df.method==a].set_index("task").sort_index()
    bb=df[df.method==b].set_index("task").sort_index()
    assert aa.index.equals(bb.index) and (aa.group==bb.group).all()
    d=aa.success-bb.success
    groups=pd.DataFrame({"d":d,"group":aa.group}).groupby("group").d.agg(["sum","size"])
    rng=np.random.default_rng(20261210)
    idx=rng.integers(0,len(groups),(50000,len(groups)))
    draws=groups["sum"].values[idx].sum(1)/groups["size"].values[idx].sum(1)
    lo,hi=np.quantile(draws,[.025,.975])
    # Exact distribution of independent sign flips of whole paired cluster contributions.
    # Integer-valued shifts permit a small dynamic program despite 42 independent starts.
    mass={0:1}
    for total in groups["sum"]:
        nextmass={}
        for v,count in mass.items():
            for shift in (total,-total):
                nextmass[v+shift]=nextmass.get(v+shift,0)+count
        mass=nextmass
    p=sum(n for v,n in mass.items() if abs(v)>=abs(d.sum()))/sum(mass.values())
    speed=float((bb.seconds/aa.seconds).median())
    return dict(a=a,b=b,delta=d.mean(),lo=lo,hi=hi,gain=int((d>0).sum()),loss=int((d<0).sum()),p=p,
                speedup=speed,noninferior=bool(np.ptp(draws)>0 and lo>-.03 and speed>=1.5))

def run(root):
    tasks=json.loads((HERE/"validation.json").read_text())
    records=[]; contrasts=[];report=[]
    for combo in SETS:
        methods=["dense","window_1","window_21","early","icem"] if combo=="pt" else ["dense","early","late","icem"]
        if (root/combo/"adaptive").exists():methods.append("adaptive")
        ratio_done=combo=="pt" and all((root/combo/"window_1_ratio"/f"{t['task_id']}.json").exists() for t in tasks)
        if ratio_done:
            methods.append("window_1_ratio")
        for t in tasks:
            i=t["task_id"]
            folder=root/combo
            ref=json.loads((folder/"dense"/f"{i}.json").read_text())
            dense=np.load(folder/"dense"/f"{i}.npy")
            for m in methods:
                r=json.loads((folder/m/f"{i}.json").read_text())
                for key in ["gpu","initial_hash","goal_hash","goal","environment_seed","planning_seed"]:
                    assert r[key]==ref[key],(combo,i,m,key)
                mu=np.load(folder/m/f"{i}.npy")
                end=20 if m=="window_21" else 10 if m=="early" else 1 if m=="late" else 0
                np.testing.assert_array_equal(mu[:end],dense[:end])
                assert len(r["counts"])==30
                assert sum(r["counts"])==(9000 if m=="dense" else 7800 if m.startswith("window") else 4200)
                delta=np.asarray(r["goal"])-r["final"]
                err=float(np.linalg.norm(delta[:2 if combo=="maze" else 4]))
                records.append(dict(combo=combo,method=m,task=i,group=i if combo=="maze" else t["trajectory_id"],
                                    seconds=r["seconds"],success=int(r["success"]),terminal_error=err,
                                    full_rms=float(((mu[-1]-dense[-1])**2).mean()**.5),gpu=r["gpu"],
                                    speedup=ref["seconds"]/r["seconds"]))
        sub=pd.DataFrame([r for r in records if r["combo"]==combo])
        pairs=[("window_21","window_1"),("window_1","dense"),("window_21","dense"),("early","dense"),("icem","early"),("icem","dense")] if combo=="pt" else [
              ("early","late"),("early","dense"),("icem","early"),("icem","dense")]
        if ratio_done:
            pairs.extend([("window_1_ratio","window_1"),("window_1_ratio","dense")])
        if "adaptive" in methods:
            pairs.append(("adaptive","early"))
        for a,b in pairs:contrasts.append(dict(combo=combo,**compare(sub,a,b)))
        for m,g in sub.groupby("method"):
            report.append(dict(combo=combo,method=m,success=int(g.success.sum()),n=len(g),p50=g.seconds.median(),
                    p95=g.seconds.quantile(.95),speed=g.speedup.median(),median_error=g.terminal_error.median()))
    cc=pd.DataFrame(contrasts)
    h=cc.query("a=='early' and b=='late'").sort_values("p")
    assert len(h)==2
    cc["holm_p"]=np.nan
    cc.loc[h.index,"holm_p"]=np.minimum(1,np.maximum.accumulate([2*h.p.iloc[0],h.p.iloc[1]]))
    pd.DataFrame(records).to_csv(root/"paired.csv",index=False)
    pd.DataFrame(report).to_csv(root/"summary.csv",index=False)
    cc.to_csv(root/"contrasts.csv",index=False)
    return pd.DataFrame(report),cc
if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("root",type=Path);print(run(p.parse_args().root))
