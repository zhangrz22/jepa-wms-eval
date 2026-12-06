"""Run paired CEM interventions, pinned per task to an idle GPU."""
import argparse
import fcntl
import json
import os
from pathlib import Path
import sys
from time import perf_counter

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent/"pusht_recovery"))
import run as shared
from benchmark import configure_paths,config_for
from pusht_gpu_utils import probe

SETS={"pt":("pusht","dino-wm"),"jepa":("pusht","jepa-wm"),"maze":("pointmaze","dino-wm")}
ARMS=["dense","early","late","uniform","icem","adaptive"]
WINDOWS=[f"window_{i}" for i in (1,6,11,21)]+["window_1_ratio","window_21_ratio"]

def work(args,card):
    import numpy as np
    import torch
    from omegaconf import OmegaConf
    from einops import rearrange
    from evals.simu_env_planning.planning.gc_agent import GC_Agent
    from evals.simu_env_planning.planning.common.parser import parse_cfg
    from evals.simu_env_planning.planning.utils import set_seed
    from evals.simu_env_planning.eval import init_module
    from evals.simu_env_planning.envs.init import make_env
    from evals.utils import make_datasets
    from app.plan_common.datasets.pusht_dset import PushTDataset
    from policies import install
    torch.set_num_threads(2)
    heldout=args.stage!="development"
    tasks=json.loads((HERE/("validation.json" if heldout else "tasks.json")).read_text())
    labels=["pt","maze","jepa"]
    if args.stage in {"confirmation96","ablation96"}:
        tasks=json.loads((HERE.parent/"pusht_recovery"/"validation.json").read_text())["tasks"]
        labels=["pt"]
    if args.stage=="ratio42":
        labels=["pt"]
    for label in np.roll(labels,args.slot%3):
        dst=args.output/label
        arms=ARMS+(WINDOWS if label=="pt" else [])
        if heldout:
            arms=(["dense","window_1","window_21","early","icem"] if label=="pt" else ["dense","early","late","icem"])
            if args.adaptive_only:
                arms=["adaptive"]
        if args.stage in {"confirmation96","ablation96"}:
            arms=["icem_white" if args.stage=="ablation96" else "icem"]
        ids=[i for i in range(len(tasks) if heldout or label=="pt" else 10) if i%args.slots==args.slot]
        if args.stage=="ratio42":
            arms=["window_1_ratio"]
            ids=[]
            for task in tasks:
                i=task["task_id"]
                ref=json.loads((dst/"dense"/f"{i}.json").read_text())
                if ref["gpu"]==card["uuid"]:
                    ids.append(i)
        if not any(not (dst/name/f"{i}.json").exists() for i in ids for name in arms):continue
        dataset,model_name=SETS[label]
        raw=config_for(dataset,model_name)
        raw["logging"]["tqdm_silent"]=True
        cfg=parse_cfg(OmegaConf.create(dict(raw,work_dir=".")))
        cfg.rank,cfg.world_size,cfg.local_seed,cfg.device=0,1,1,"cuda:0"
        cfg.frameskip=cfg.model_kwargs.data.custom.frameskip
        set_seed(cfg.meta.seed)
        kw=raw["model_kwargs"]
        ds,pp=make_datasets(kw["data"],kw["data_aug"])
        if dataset=="pusht" and not heldout:
            ds=PushTDataset(data_path=Path(os.environ["JEPAWM_DSET"])/"pusht_noise/train",transform=pp.transform)
        model=init_module(folder=raw["folder"],checkpoint=kw["checkpoint"],module_name=kw["module_name"],
            model_kwargs=kw["pretrain_kwargs"],device=torch.device("cuda:0"),cfgs_data=kw["data"],
            wrapper_kwargs=kw["wrapper_kwargs"],action_dim=ds.action_dim,proprio_dim=ds.proprio_dim,preprocessor=pp)
        env=make_env(cfg)
        warmed=False
        for i in ids:
            task=tasks[i]
            for name in np.roll(arms,i%len(arms)):
                folder=dst/name;folder.mkdir(parents=True,exist_ok=True)
                path=folder/f"{i}.json"
                if path.exists():continue
                cfg.local_seed=task["planning_seed"]
                agent=GC_Agent(cfg,model,ds,pp)
                obs,target,goal=shared.prepare_task(cfg,ds,agent,env,task)
                if not warmed:
                    warm=GC_Agent(cfg,model,ds,pp)
                    warm.planner.iterations=2
                    warm.set_goal(target);warm.act(obs,steps_left=cfg.planner.horizon);torch.cuda.synchronize()
                    del warm
                    warmed=True
                agent.set_goal(target);torch.cuda.synchronize()
                start=perf_counter()
                trace=install(agent.planner,name,115000+i)
                action=agent.act(obs,steps_left=cfg.planner.horizon)
                torch.cuda.synchronize()
                elapsed=perf_counter()-start
                details=trace()
                means=details.pop("means")
                assert len(means)==30 and sum(details["counts"])==(9000 if name=="dense" else 7800 if name.startswith("window") else 4200)
                np.testing.assert_array_equal(means[-1],action.numpy())
                physical=pp.denormalize_actions(rearrange(action,"t (f d) -> (t f) d",d=env.action_dim))
                _,_,_,infos=env.step_multiple(physical)
                state=infos[-1]["state"]; score=env.eval_state(goal,state)
                result=dict(task=i,trajectory=task["trajectory_id"] if dataset=="pusht" else None,
                    planning_seed=task["planning_seed"],environment_seed=task["environment_seed"],dataset=dataset,
                    model=model_name,method=str(name),goal=goal.tolist(),final=state.tolist(),success=bool(score["success"]),
                    seconds=elapsed,gpu=card["uuid"],initial_hash=shared.digest(obs["visual"]),goal_hash=shared.digest(target["visual"]),
                    action_hash=shared.digest(action),**details)
                np.save(folder/f"{i}.npy",means)
                tmp=path.with_suffix(".tmp");tmp.write_text(json.dumps(result,allow_nan=False));tmp.replace(path)
                print(label,i,name,result["success"],elapsed,flush=True)
        env.close()
        del model,env,agent,ds,pp,trace
        import gc
        gc.collect();torch.cuda.empty_cache()
if __name__=="__main__":
    p=argparse.ArgumentParser()
    for k in ("gpu","slot","slots"):p.add_argument("--"+k,type=int,required=True)
    p.add_argument("--output",type=Path,required=True)
    p.add_argument("--stage",choices=["development","validation","confirmation96","ratio42","ablation96"],default="development")
    p.add_argument("--adaptive-only",action="store_true")
    a=p.parse_args();configure_paths()
    card=next(g for g in probe()["gpus"] if g["index"]==a.gpu)
    with open(f"/tmp/pusht-{card['uuid']}.lock","a") as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        assert next(g for g in probe()["gpus"] if g["uuid"]==card["uuid"])["idle"]
        os.environ["CUDA_VISIBLE_DEVICES"]=card["uuid"];os.environ["GPUS"]=os.environ.get("INTERVENTION_RENDER_DEVICE",str(a.gpu))
        work(a,card)
