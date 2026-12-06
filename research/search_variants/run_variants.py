import argparse
import fcntl
import json
import os
import sys
import time
from pathlib import Path

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent/"cem_interventions"))
from study import shared,probe
from variants import configure


def run(args,card):
    import numpy as np
    import torch
    from evals.simu_env_planning.envs.init import make_env
    from evals.simu_env_planning.planning.gc_agent import GC_Agent
    tasks=json.loads((HERE.parent/"cem_interventions/tasks.json").read_text())
    if args.confirm:
        tasks=json.loads((HERE.parent/"pusht_recovery/validation.json").read_text())["tasks"]
    if args.boundary_rule and not args.prior_bank:
        tasks=json.loads((HERE.parent/"adaptive_precision/tasks.json").read_text())
    cfg,ds,pp,model=shared.load_model("val" if args.confirm else "train")
    env=make_env(cfg)
    torch.set_num_threads(2)
    setup=configure
    if args.precision:
        sys.path.insert(0,str(HERE.parent/"precision"))
        from scoring import configure as setup
    if args.boundary_rule:
        from functools import partial
        sys.path.insert(0,str(HERE.parent/"adaptive_precision"))
        from boundary import configure as configure_boundary
        rule=json.loads(args.boundary_rule.read_text())
        setup=partial(configure_boundary,multiplier=rule["multiplier"],donor_widths=rule.get("donor_widths"))
    warm=True
    for i in range(args.slot,len(tasks),args.slots):
        arms=["matched"] if args.matched else ["icem","exchange","diverge","random_depth","stop","fixed16"]
        if args.spectral:
            arms=["spectrum","scheduled","reverse","uniform_work","stop_round_only"]
        if args.precision:
            arms=["fixed16","cache","fp16","rerank"]
        if args.confirm:
            arms=json.loads(args.confirm.read_text())
        for method in np.roll(arms,i%len(arms)):
            dest=args.output/method/f"{i}.json"
            if dest.exists():continue
            dest.parent.mkdir(parents=True,exist_ok=True)
            t=tasks[i]
            cfg.local_seed=t["planning_seed"]
            agent=GC_Agent(cfg,model,ds,pp)
            obs,target,goal=shared.prepare_task(cfg,ds,agent,env,t)
            if warm:
                extra=GC_Agent(cfg,model,ds,pp)
                extra.planner.iterations=2
                extra.set_goal(target)
                extra.act(obs,steps_left=6)
                warm=False
            agent.set_goal(target)
            limit=16 if args.precision or method in ("fixed16","spectrum16") else 30
            if method=="stop_round_only":
                limit=json.loads((args.output/"stop"/f"{i}.json").read_text())["rounds"]
            if method=="matched":
                limit=json.loads((args.output/"stop"/f"{(i+1)%len(tasks)}.json").read_text())["rounds"]
            torch.cuda.synchronize()
            start=time.perf_counter()
            act,stats,audit=setup(agent,"spectrum" if method=="spectrum16" else method,i,limit)
            with torch.inference_mode():
                action=act(obs,steps_left=6)
                torch.cuda.synchronize()
                seconds=time.perf_counter()-start
                diagnostics=audit()
            _,_,_,infos=env.step_multiple(pp.denormalize_actions(action.reshape(30,2)))
            state=infos[-1]["state"]
            rounds,steps=stats()
            result=dict(task=i,method=str(method),rounds=rounds,steps=steps,seconds=seconds,
                        planning_seed=t["planning_seed"],environment_seed=t["environment_seed"],
                        gpu=card["uuid"],success=bool(env.eval_state(goal,state)["success"]),
                        initial=shared.digest(obs["visual"]),goal=shared.digest(target["visual"]),
                        action=shared.digest(action),final=state.tolist())
            if diagnostics:
                result.update(diagnostics)
            tmp=dest.with_suffix(".tmp")
            tmp.write_text(json.dumps(result,allow_nan=False));tmp.replace(dest)
            print(i,method,rounds,seconds,result["success"],flush=True)
    env.close()


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("output",type=Path);p.add_argument("--matched",action="store_true")
    p.add_argument("--prior-bank",action="store_true")
    p.add_argument("--boundary-rule",type=Path)
    p.add_argument("--precision",action="store_true")
    p.add_argument("--confirm",type=Path)
    p.add_argument("--spectral",action="store_true")
    for k in ("gpu","slot","slots"):p.add_argument("--"+k,type=int,required=True)
    a=p.parse_args()
    shared.configure_paths()
    card=next(g for g in probe()["gpus"] if g["index"]==a.gpu)
    with open(f"/tmp/pusht-{card['uuid']}.lock","a") as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        assert next(g for g in probe()["gpus"] if g["uuid"]==card["uuid"])["idle"]
        os.environ["CUDA_VISIBLE_DEVICES"]=card["uuid"]
        run(a,card)
