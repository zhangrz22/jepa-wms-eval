"""Audit reduced-precision elite selection using archived dense candidate pools."""
import argparse
import fcntl
import json
import os
from pathlib import Path
import sys

import numpy as np
import pandas as pd
import torch
from scipy.stats import spearmanr

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent/"pusht_recovery"))
import run as shared
from pusht_gpu_utils import probe
from evals.simu_env_planning.envs.init import make_env
from evals.simu_env_planning.planning.gc_agent import GC_Agent


def audit(capture,out,save_scores=False):
    manifest=json.loads((HERE.parent/"pusht_recovery/development.json").read_text())
    cfg,ds,pp,model=shared.load_model("train")
    env=make_env(cfg)
    records=[]
    for t in manifest["tasks"]:
        i=t["task_id"]; base=capture/f"task_{i:04}"
        saved=json.loads((base/"result.json").read_text())
        with np.load(base/"pools.npz") as data:
            acts=data["actions"];costs=data["costs"]
        agent=GC_Agent(cfg,model,ds,pp)
        obs,target,_=shared.prepare_task(cfg,ds,agent,env,t)
        assert shared.digest(obs["visual"])==saved["initial_frame_sha256"]
        assert shared.digest(target["visual"])==saved["goal_frame_sha256"]
        agent.set_goal(target)
        z=model.encode(obs.to(cfg.device).unsqueeze(0),act=True)
        for r in (0,4,9,15):
            actions=torch.from_numpy(acts[r].reshape(300,6,10)).to(cfg.device).transpose(0,1).contiguous()
            with torch.autocast("cuda",dtype=torch.float16):
                pred=agent.planner.unroll(z,actions)
            approx=agent.planner.objective(pred.apply(lambda x:x.float()),actions).cpu().numpy()
            exact=costs[r]
            ref=agent.planner.cost_function(actions[:,:3].contiguous(),z).cpu().numpy()
            np.testing.assert_allclose(ref,exact[:3],atol=1e-4,rtol=1e-4)
            if save_scores:
                np.savez(out/f"scores_{i}_{r+1}.npz",approx=approx,exact=exact)
            true=np.argsort(exact)[:10]
            order=np.argsort(approx)
            records.append(dict(task=i,round=r+1,spearman=spearmanr(approx,exact).statistic,
                            recall10=len(set(true)&set(order[:10]))/10,
                            recall20=len(set(true)&set(order[:20]))/10,
                            top1=int(true[0]==order[0]),max_error=float(abs(approx-exact).max())))
    env.close()
    df=pd.DataFrame(records)
    df.to_csv(out/"ranks.csv",index=False)
    print(df.groupby("round").mean().to_string())


if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("capture",type=Path);p.add_argument("out",type=Path)
    p.add_argument("--save-scores",action="store_true")
    p.add_argument("--gpu",type=int,required=True);a=p.parse_args()
    shared.configure_paths();g=next(x for x in probe()["gpus"] if x["index"]==a.gpu)
    with open(f"/tmp/pusht-{g['uuid']}.lock","a") as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        assert next(x for x in probe()["gpus"] if x["index"]==a.gpu)["idle"]
        os.environ["CUDA_VISIBLE_DEVICES"]=g["uuid"]
        with torch.inference_mode():audit(a.capture,a.out,a.save_scores)
