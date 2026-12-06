"""Replay each CEM update from the same physical start for the Push-T window arms."""
import argparse
import json
import os
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import numpy as np
import pandas as pd
import torch
from study import HERE, WINDOWS, configure_paths
from app.plan_common.datasets.pusht_dset import ACTION_MEAN,ACTION_STD
from evals.simu_env_planning.envs.pusht_env.pusht_env import PushTEnv


def run(item):
    root, task, state=item
    i=task["task_id"]
    env=PushTEnv(with_velocity=True,with_target=True)
    env._render_frame=lambda *args,**kwargs:None
    rows=[]
    try:
        for name in ["dense",*WINDOWS]:
            base=root/"pt"/name
            if not (base/f"{i}.json").exists():return []
            record=json.loads((base/f"{i}.json").read_text())
            means=np.load(base/f"{i}.npy")
            for r,mean in enumerate(means):
                env.seed(task["environment_seed"]);env.reset_to_state=state;env.reset()
                for a in (torch.as_tensor(mean.reshape(30,2))*ACTION_STD+ACTION_MEAN).numpy():
                    _,_,_,info=env.step(a)
                final=info["state"]
                delta=np.asarray(record["goal"])-final
                err=float(np.linalg.norm(delta[:4]))
                angle=min(abs(delta[4]),2*np.pi-abs(delta[4]))
                if r==29:
                    np.testing.assert_allclose(final,record["final"],atol=1e-5,rtol=0)
                    assert (err<20 and angle<np.pi/9)==record["success"]
                rows.append(dict(task=i,method=name,round=r+1,position=err,
                            success=int(err<20 and angle<np.pi/9),angle=angle,
                            pusher_error=float(np.linalg.norm(delta[:2])),object_error=float(np.linalg.norm(delta[2:4]))))
    finally:
        env.close()
    return rows


if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("output",type=Path);args=p.parse_args()
    configure_paths();torch.set_num_threads(1)
    root=Path(os.environ["JEPAWM_DSET"])/"pusht_noise/train"
    states=torch.load(root/"states.pth").float()
    velocities=torch.load(root/"velocities.pth").float()
    tasks=json.loads((HERE/"tasks.json").read_text())
    items=[(args.output,t,torch.cat([states[t["trajectory_id"],t["offset"]],velocities[t["trajectory_id"],t["offset"]]]).numpy()) for t in tasks]
    with ProcessPoolExecutor(max_workers=6) as ex:
        rows=[r for result in ex.map(run,items) for r in result]
    if len(rows)!=20*7*30:raise ValueError(f"Incomplete physical traces: {len(rows)}")
    pd.DataFrame(rows).to_csv(args.output/"replay.csv",index=False)
