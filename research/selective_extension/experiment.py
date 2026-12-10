"""Run paired real-simulator decisions on preselected source trajectories."""
import argparse
import fcntl
import json
import os
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent/"cem_interventions"))
sys.path.insert(0,str(HERE.parent/"adaptive_precision"))
from study import shared, probe


def run(args, card):
    import torch
    from methods import configure
    from evals.simu_env_planning.envs.init import make_env
    from evals.simu_env_planning.planning.gc_agent import GC_Agent

    torch.set_num_threads(2)
    cfg, ds, pp, model = shared.load_model("train")
    env = make_env(cfg)
    tasks = json.loads((HERE/(args.split+".json")).read_text())
    warm = True
    for t in tasks[args.slot::args.slots]:
        i = t["task_id"]
        cfg.local_seed = t["planning_seed"]
        shift = (i//args.slots+args.gpu)%len(args.methods)
        for label in args.methods[shift:]+args.methods[:shift]:
            result = args.output/label/f"{i}.json"
            if result.exists():
                continue
            result.parent.mkdir(parents=True,exist_ok=True)
            agent = GC_Agent(cfg,model,ds,pp)
            obs,target,goal = shared.prepare_task(cfg,ds,agent,env,t)
            agent.set_goal(target)
            with torch.inference_mode():
                if warm:
                    extra = GC_Agent(cfg,model,ds,pp)
                    extra.set_goal(target)
                    extra.planner.iterations = 2
                    extra.act(obs,steps_left=6)
                    warm = False
                torch.cuda.synchronize()
                start = time.perf_counter()
                method,*options = label.split("-")
                depth, frac = (int(options[0]),int(options[1])/100) if options else (2,.5)
                if method == "audit":
                    import diagnostic
                    act, records = diagnostic.configure(agent,i)
                else:
                    act = configure(agent,method,i,depth,frac)
                action = act(obs,steps_left=6)
                torch.cuda.synchronize()
                seconds = time.perf_counter()-start
            if method == "audit":
                import numpy as np
                np.savez_compressed(result.with_suffix(".npz"),**records)
            _,_,_,infos = env.step_multiple(pp.denormalize_actions(action.reshape(30,2)))
            state = infos[-1]["state"]
            row = dict(task=t,method=label,seconds=seconds,gpu=card["uuid"],action=shared.digest(action),
                       initial=shared.digest(obs["visual"]),goal=shared.digest(target["visual"]),
                       success=bool(env.eval_state(goal,state)["success"]),final=state.tolist())
            temp = result.with_suffix(".tmp")
            temp.write_text(json.dumps(row,allow_nan=False))
            temp.replace(result)
    env.close()


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("output",type=Path)
    p.add_argument("split",choices=["development","confirmation"])
    p.add_argument("methods",nargs="+")
    p.add_argument("--gpu",type=int,required=True)
    p.add_argument("--slots",type=int,default=10)
    p.add_argument("--slot",type=int)
    args = p.parse_args()
    if args.slot is None:
        args.slot = args.gpu
    shared.configure_paths()
    card = next(g for g in probe()["gpus"] if g["index"]==args.gpu)
    with open(f"/tmp/pusht-{card['uuid']}.lock","a") as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        assert next(g for g in probe()["gpus"] if g["uuid"]==card["uuid"])["idle"]
        os.environ["CUDA_VISIBLE_DEVICES"]=card["uuid"]
        run(args,card)
