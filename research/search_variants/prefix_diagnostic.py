"""Do neighboring action prefixes with divergent latents finish in different physical states?"""
import argparse
import json
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from scipy.stats import spearmanr

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent/"pusht_recovery"))
import run as shared
from pusht_gpu_utils import probe
from app.plan_common.datasets.pusht_dset import ACTION_MEAN, ACTION_STD
from evals.simu_env_planning.envs.init import make_env
from evals.simu_env_planning.envs.pusht_env.pusht_env import PushTEnv
from evals.simu_env_planning.planning.gc_agent import GC_Agent


def measure(out, capture):
    tasks=json.loads((HERE.parent/"pusht_recovery/development.json").read_text())["tasks"]
    cfg,ds,pp,model=shared.load_model("train")
    env=make_env(cfg)
    physics=PushTEnv(with_velocity=True,with_target=True)
    physics._render_frame=lambda *a,**kw:None
    data=Path(os.environ["JEPAWM_DSET"])/"pusht_noise/train"
    states,vel=[torch.load(data/f"{k}.pth").numpy() for k in ("states","velocities")]
    rows=[]
    for i,t in enumerate(tasks):
        folder=capture/f"task_{i:04}"
        stored=json.loads((folder/"result.json").read_text())
        with np.load(folder/"pools.npz") as pool:
            actions,cost=pool["actions"],pool["costs"]
        agent=GC_Agent(cfg,model,ds,pp)
        obs,target,goal=shared.prepare_task(cfg,ds,agent,env,t)
        assert shared.digest(obs["visual"])==stored["initial_frame_sha256"]
        assert shared.digest(target["visual"])==stored["goal_frame_sha256"]
        with torch.inference_mode():
            z=model.encode(obs.to(cfg.device).unsqueeze(0),act=True)
            for r in (0,4,9,19):
                ix=np.random.default_rng(90800+i*30+r).choice(300,40,replace=False)
                batch=torch.from_numpy(actions[r,ix].reshape(40,6,10)).to(cfg.device).transpose(0,1)
                dist=torch.cdist(batch[:2].transpose(0,1).reshape(40,-1),batch[:2].transpose(0,1).reshape(40,-1))
                dist.fill_diagonal_(float("inf"))
                near=dist.argmin(1)
                visual=model.unroll(z,batch[:2])["visual"][-1].flatten(1)
                gap=(visual-visual[near]).square().mean(1).cpu().numpy()
                endpoints=[]
                pos=t["trajectory_id"],t["offset"]
                for seq in batch.transpose(0,1).cpu().reshape(40,30,2):
                    physics.seed(t["environment_seed"])
                    physics.reset_to_state=np.r_[states[pos],vel[pos]]
                    physics.reset()
                    for a in (seq*ACTION_STD+ACTION_MEAN).numpy():
                        _,_,_,info=physics.step(a)
                    endpoints.append(info["state"].copy())
                physical=np.asarray(endpoints)
                neighbor=near.cpu().numpy()
                delta=physical-physical[neighbor]
                object_gap=np.maximum(np.linalg.norm(delta[:,2:4],axis=1)/20,
                                      np.abs((delta[:,4]+np.pi)%(2*np.pi)-np.pi)/(np.pi/9))
                for j in range(40):
                    rows.append(dict(task=i,round=r+1,j=j,neighbor=neighbor[j],latent=gap[j],
                                     prefix=dist[j,near[j]].item(),terminal_object=object_gap[j],
                                     costgap=abs(cost[r,ix[j]]-cost[r,ix[neighbor[j]]])))
    df=pd.DataFrame(rows)
    df.to_csv(out/"prefix_pairs.csv",index=False)
    summarize(df,out)
    env.close();physics.close()


def summarize(df,out):
    results=[]
    for (i,r),g in df.groupby(["task","round"]):
        # Fractional credit for ties at the quartile; omit pools with no discrimination.
        cutoff=g.terminal_object.nlargest(10).iloc[-1]
        weights=(g.terminal_object>cutoff).astype(float)
        tied=g.terminal_object==cutoff
        weights[tied]=(10-weights.sum())/tied.sum()
        recall=weights.loc[g.latent.nlargest(10).index].sum()/10 if g.terminal_object.nunique()>1 else np.nan
        ranks=g[["prefix","latent","terminal_object"]].rank().to_numpy()
        design=np.column_stack([np.ones(len(g)),ranks[:,0]])
        residual=ranks[:,1:]-design@np.linalg.lstsq(design,ranks[:,1:],rcond=None)[0]
        partial=np.corrcoef(residual.T)[0,1] if residual.std(0).min()>1e-8 else np.nan
        results.append(dict(task=i,round=r,partial_rho=partial,rho=spearmanr(g.latent,g.terminal_object).statistic,
                            action_rho=spearmanr(g.prefix,g.terminal_object).statistic,
                            cost_rho=spearmanr(g.latent,g.costgap).statistic,
                            recall=recall))
    measures=pd.DataFrame(results)
    measures.to_csv(out/"prefix_tasks.csv",index=False)
    per_task=measures.drop(columns="round").groupby("task").mean()
    rng=np.random.default_rng(9931)
    idx=rng.integers(0,len(per_task),(50000,len(per_task)))
    report=[]
    for key in per_task.columns:
        values=per_task[key].to_numpy()
        lo,hi=np.nanquantile(np.nanmean(values[idx],axis=1),[.025,.975])
        report.append(dict(metric=key,mean=np.nanmean(values),lo=lo,hi=hi,
                           valid_pools=int(measures[key].notna().sum())))
    pd.DataFrame(report).to_csv(out/"prefix_summary.csv",index=False)


if __name__=="__main__":
    import fcntl
    p=argparse.ArgumentParser();p.add_argument("output",type=Path);p.add_argument("capture",type=Path)
    p.add_argument("--gpu",type=int,required=True);a=p.parse_args();shared.configure_paths()
    g=next(g for g in probe()["gpus"] if g["index"]==a.gpu)
    with open(f"/tmp/pusht-{g['uuid']}.lock","a") as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        assert next(x for x in probe()["gpus"] if x["index"]==a.gpu)["idle"]
        os.environ["CUDA_VISIBLE_DEVICES"]=g["uuid"]
        measure(a.output,a.capture)
