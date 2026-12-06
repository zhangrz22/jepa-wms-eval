"""Validate the fixed16 policy on the three historical 42-task combinations."""
import argparse
import fcntl
import json
import os
import sys
from pathlib import Path
from time import perf_counter

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent/"cem_interventions"))
from study import SETS, config_for, configure_paths, probe, shared
from variants import configure


def measure(out, archive, card, precision=False, boundary_method=None, rule=None):
    import torch
    from omegaconf import OmegaConf
    from evals.simu_env_planning.planning.common.parser import parse_cfg
    from evals.simu_env_planning.planning.gc_agent import GC_Agent
    from evals.simu_env_planning.envs.init import make_env
    from evals.simu_env_planning.eval import init_module
    from evals.utils import make_datasets
    from evals.simu_env_planning.planning.utils import set_seed
    setup=configure
    method="rerank" if precision else "fixed16"
    if precision:
        sys.path.insert(0,str(HERE.parent/"precision"))
        from scoring import configure as setup
    if boundary_method:
        from functools import partial
        sys.path.insert(0,str(HERE.parent/"adaptive_precision"))
        from boundary import configure as configure_boundary
        setup=partial(configure_boundary,multiplier=json.loads(rule.read_text())["multiplier"])
        method=boundary_method
    tasks=json.loads((HERE.parent/"cem_interventions/validation.json").read_text())
    torch.set_num_threads(2)
    for combo,(dataset,model_name) in SETS.items():
        refs=[json.loads((archive/combo/"icem"/f"{i}.json").read_text()) for i in range(42)]
        folder=out/combo
        ids=[i for i,ref in enumerate(refs) if ref["gpu"]==card["uuid"] and not (folder/f"{i}.json").exists()]
        if not ids:continue
        folder.mkdir(parents=True,exist_ok=True)
        raw=config_for(dataset,model_name)
        raw["logging"]["tqdm_silent"]=True
        cfg=parse_cfg(OmegaConf.create(dict(raw,work_dir=".")))
        cfg.rank,cfg.world_size,cfg.local_seed,cfg.device=0,1,1,"cuda:0"
        cfg.frameskip=cfg.model_kwargs.data.custom.frameskip
        set_seed(cfg.meta.seed)
        kw=raw["model_kwargs"]
        ds,pp=make_datasets(kw["data"],kw["data_aug"])
        model=init_module(folder=raw["folder"],checkpoint=kw["checkpoint"],module_name=kw["module_name"],
            model_kwargs=kw["pretrain_kwargs"],device=torch.device("cuda:0"),cfgs_data=kw["data"],
            wrapper_kwargs=kw["wrapper_kwargs"],action_dim=ds.action_dim,proprio_dim=ds.proprio_dim,preprocessor=pp)
        env=make_env(cfg)
        for i in ids:
            t=tasks[i];ref=refs[i]
            cfg.local_seed=t["planning_seed"]
            agent=GC_Agent(cfg,model,ds,pp)
            obs,target,goal=shared.prepare_task(cfg,ds,agent,env,t)
            assert shared.digest(obs["visual"])==ref["initial_hash"] and shared.digest(target["visual"])==ref["goal_hash"]
            assert all(ref[k]==t[k] for k in ("planning_seed","environment_seed"))
            if i==ids[0]:
                warm=GC_Agent(cfg,model,ds,pp);warm.planner.iterations=2
                warm.set_goal(target);warm.act(obs,steps_left=6);del warm
            agent.set_goal(target);torch.cuda.synchronize()
            start=perf_counter()
            act,stats,audit=setup(agent,method,i,16)
            with torch.inference_mode():
                action=act(obs,steps_left=6)
                torch.cuda.synchronize()
            seconds=perf_counter()-start
            diagnostics=audit()
            _,_,_,infos=env.step_multiple(pp.denormalize_actions(action.reshape(30,2)))
            state=infos[-1]["state"]
            rounds,steps=stats()
            if boundary_method:
                assert rounds==16 and steps==6*(3069+sum(diagnostics["widths"]))
            else:
                assert (rounds,steps)==(16,20334 if precision else 18414)
            result=dict(task=i,method=method,success=int(env.eval_state(goal,state)["success"]),seconds=seconds,
                        gpu=card["uuid"],steps=steps,action=shared.digest(action),final=state.tolist(),
                        initial=ref["initial_hash"],goal=ref["goal_hash"])
            if diagnostics:
                result.update(diagnostics)
            dest=folder/f"{i}.json"
            tmp=dest.with_suffix(".tmp");tmp.write_text(json.dumps(result,allow_nan=False));tmp.replace(dest)
        env.close()
        del act, agent, model, env, ds, pp
        import gc
        gc.collect();torch.cuda.empty_cache()


def report(out,archive):
    import pandas as pd
    from validation_stats import compare
    tasks=json.loads((HERE.parent/"cem_interventions/validation.json").read_text())
    rows=[];contrasts=[]
    for combo in SETS:
        for i,t in enumerate(tasks):
            for m in ("dense","icem","fixed16"):
                src=(out/combo if m=="fixed16" else archive/combo/m)/f"{i}.json"
                r=json.loads(src.read_text())
                rows.append(dict(combo=combo,task=i,group=i if combo=="maze" else t["trajectory_id"],
                            method=m,success=int(r["success"]),seconds=r["seconds"]))
        sub=pd.DataFrame(rows).query("combo==@combo")
        for b in ("dense","icem"):
            contrasts.append(dict(combo=combo,**compare(sub,"fixed16",b)))
    data=pd.DataFrame(rows)
    data.to_csv(out/"paired.csv",index=False)
    data.groupby(["combo","method"]).agg(wins=("success","sum"),p50=("seconds","median"),
        p95=("seconds",lambda s:s.quantile(.95))).to_csv(out/"summary.csv")
    pd.DataFrame(contrasts).drop(columns="noninferior").to_csv(out/"contrasts.csv",index=False)


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("out",type=Path);p.add_argument("archive",type=Path);p.add_argument("--gpu",type=int);p.add_argument("--precision",action="store_true")
    p.add_argument("--boundary-method",choices=["gap","top14"])
    p.add_argument("--rule",type=Path)
    a=p.parse_args()
    if a.boundary_method and (not a.rule or a.gpu is None or a.precision):
        p.error("boundary measurements require --gpu and --rule")
    if a.gpu is None:
        if a.precision:
            p.error("use research/precision/transfer_report.py for precision comparisons")
        report(a.out,a.archive)
    else:
        configure_paths();card=next(c for c in probe()["gpus"] if c["index"]==a.gpu)
        with open(f"/tmp/pusht-{card['uuid']}.lock","a") as lock:
            fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
            assert next(c for c in probe()["gpus"] if c["index"]==a.gpu)["idle"]
            os.environ["CUDA_VISIBLE_DEVICES"]=card["uuid"]
            os.environ["GPUS"]=os.getenv("INTERVENTION_RENDER_DEVICE",str(a.gpu))
            measure(a.out,a.archive,card,a.precision,a.boundary_method,a.rule)
