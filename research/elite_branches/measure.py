"""Physical counterfactuals for alternative elite aggregation rules."""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent/"pusht_recovery"))
import run as shared
from app.plan_common.datasets.pusht_dset import ACTION_MEAN, ACTION_STD
from evals.simu_env_planning.envs.pusht_env.pusht_env import PushTEnv


def partition(actions):
    paths = actions.cumsum(axis=1)[:,4::5].reshape(len(actions),-1)
    dist = ((paths[:,None]-paths[None,:])**2).sum(-1)
    a,b = np.unravel_index(dist.argmax(),dist.shape)
    means = paths[[a,b]]
    for _ in range(30):
        groups = ((paths[:,None]-means[None,:])**2).sum(-1).argmin(1)
        if np.unique(groups).size < 2:
            return np.ones(len(paths),dtype=bool)
        updated = np.stack([paths[groups==i].mean(0) for i in range(2)])
        if np.array_equal(updated,means):
            break
        means = updated
    return groups == groups[0]


def run(args):
    tasks = json.loads((HERE.parent/"pusht_recovery/development.json").read_text())["tasks"]
    states, vel = [torch.load(args.data/f"{k}.pth").numpy() for k in ("states","velocities")]
    env = PushTEnv(with_velocity=True,with_target=True)
    env._render_frame = lambda *a, **kw: None
    rows = []
    for t in tasks:
        i = t["task_id"]
        base = args.capture/f"task_{i:04}"
        rec = json.loads((base/"result.json").read_text())
        assert all(rec[k]==v for k,v in t.items())
        pos = (t["trajectory_id"],t["offset"])
        state = np.concatenate([states[pos],vel[pos]])
        pool = np.load(base/"pools.npz")
        actions,costs = pool["actions"],pool["costs"]
        for r in (0,4,9,19,29):
            elite = actions[r,np.argsort(costs[r])[:10]].reshape(10,30,2)
            sel = partition(elite)
            size = int(sel.sum())
            full = elite.mean(0)
            plans = dict(full=full,best=elite[0],branch=elite[sel].mean(0) if size>=2 else full,
                         other=elite[~sel].mean(0) if 0<size<10 else full)
            rng = np.random.default_rng(53000+30*i+r)
            for j in range(4):
                ix = np.r_[0,rng.choice(np.arange(1,10),size-1,replace=False)]
                plans[f"random{j}"] = elite[ix].mean(0) if size>=2 else full
            for name, plan in plans.items():
                env.seed(t["environment_seed"])
                env.reset_to_state = state
                env.reset()
                for act in (torch.from_numpy(plan)*ACTION_STD+ACTION_MEAN).numpy():
                    _,_,_,info = env.step(act)
                if r==29 and name=="full":
                    np.testing.assert_allclose(full.reshape(-1),np.array(rec["action"]).reshape(-1),atol=1e-5)
                delta = np.asarray(rec["goal_state"])-info["state"]
                error = max(np.linalg.norm(delta[:4])/20,abs((delta[4]+np.pi)%(2*np.pi)-np.pi)/(np.pi/9))
                if r==29 and name=="full":
                    assert bool(error<1)==rec["success"]
                rows.append(dict(task=i,round=r+1,method=name,size=size,error=error,success=int(error<1)))
    env.close()
    args.out.mkdir(exist_ok=True,parents=True)
    df = pd.DataFrame(rows)
    df.to_csv(args.out/"replay.csv",index=False)
    w = df.pivot(index=["task","round"],columns="method",values="success")
    w["random"] = w.filter(like="random").mean(axis=1)
    w["oracle"] = w[["branch","other"]].max(axis=1)
    metrics = w[["full","branch","best","random","oracle"]].copy()
    for a,b in [("branch","full"),("branch","random"),("branch","best")]:
        metrics[f"{a}_minus_{b}"] = w[a]-w[b]
    metrics["oracle_rescue"] = ((w.full==0)&(w.oracle==1)).astype(int)
    metrics["branch_rescue"] = ((w.full==0)&(w.branch==1)).astype(int)
    metrics["branch_loss"] = ((w.full==1)&(w.branch==0)).astype(int)
    task = metrics.groupby(level="task").mean()
    ix = np.random.default_rng(5631).integers(0,len(task),(50000,len(task)))
    summary = pd.DataFrame({k:[v.mean(),*np.quantile(v.to_numpy()[ix].mean(1),[.025,.975])] for k,v in task.items()},
                           index=["mean","lo","hi"]).T
    summary.to_csv(args.out/"summary.csv")
    print(summary)


if __name__=="__main__":
    p=argparse.ArgumentParser()
    for arg in ("capture","data","out"):
        p.add_argument(arg,type=Path)
    run(p.parse_args())
