"""Collect paired precision scores along an original-precision iCEM search."""
import argparse
import fcntl
import json
import os
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "cem_interventions"))
from study import shared, probe
from policies import install


def run(args, card):
    import torch
    from evals.simu_env_planning.envs.init import make_env
    from evals.simu_env_planning.planning.gc_agent import GC_Agent

    torch.set_num_threads(2)
    cfg, ds, pp, model = shared.load_model("train")
    env = make_env(cfg)
    tasks = json.loads((HERE / ("confirmation.json" if args.confirm else "tasks.json")).read_text())
    if args.case is not None:
        if not args.deploy:
            raise ValueError("--case requires --deploy")
        tasks = [tasks[args.case]]
    elif args.deploy and not args.confirm:
        tasks = [t for t in tasks if t["partition"] == "test" and t["task_id"] % 2 == 0]
    warm = True
    for task in tasks[args.slot::args.slots]:
        dest = args.output / f"{task['task_id']}.json"
        if dest.exists():
            continue
        cfg.local_seed = task["planning_seed"]
        agent = GC_Agent(cfg, model, ds, pp)
        obs, target, goal = shared.prepare_task(cfg, ds, agent, env, task)
        agent.set_goal(target)
        if args.deploy:
            paired_run(args, cfg, ds, pp, model, env, task, agent, obs, target, goal, warm, card)
            warm = False
            continue
        planner = agent.planner
        exact = planner.cost_function
        rounds = []

        def score(pool, z):
            reference = exact(pool, z)
            with torch.autocast("cuda", dtype=torch.float16):
                prediction = planner.unroll(z, pool)
            approx = planner.objective(prediction.apply(lambda x: x.float()), pool)
            rounds.append(dict(exact=reference.tolist(), approx=approx.tolist(),
                               elite=reference.argsort()[:10].tolist(), order=approx.argsort().tolist()))
            return reference

        planner.cost_function = score
        install(planner, "icem", cfg.local_seed)
        planner.iterations = 16
        with torch.inference_mode():
            action = agent.act(obs, steps_left=6)
        assert len(rounds) == 16
        _, _, _, infos = env.step_multiple(pp.denormalize_actions(action.reshape(30, 2)))
        result = dict(task=task, gpu=card["uuid"], rounds=rounds, action=shared.digest(action),
                      success=bool(env.eval_state(goal, infos[-1]["state"])["success"]))
        tmp = dest.with_suffix(".tmp")
        tmp.write_text(json.dumps(result, allow_nan=False))
        tmp.replace(dest)
    env.close()


def paired_run(args, cfg, ds, pp, model, env, task, agent, obs, target, goal, warm, card):
    import torch
    from evals.simu_env_planning.planning.gc_agent import GC_Agent

    sys.path.insert(0, str(HERE.parent / "adaptive_precision"))
    from boundary import configure

    if warm:
        with torch.inference_mode():
            agent.planner.iterations = 2
            agent.act(obs, steps_left=6)
    methods = ["top14", "fixed16", "reuse12"] if args.case is not None else ["top14", "fixed16"]
    if ((task["task_id"] // 2 - 4) // args.slots + args.slot) % 2:
        methods.reverse()
    if args.confirm:
        methods = ["fixed16", "top14", "top12", "reuse12"]
        shift = (task["task_id"] // args.slots + args.slot) % len(methods)
        methods = methods[shift:] + methods[:shift]
    result = dict(task=task, gpu=card["uuid"])
    for method in methods:
        agent = GC_Agent(cfg, model, ds, pp)
        obs, target, goal = shared.prepare_task(cfg, ds, agent, env, task)
        agent.set_goal(target)
        with torch.inference_mode():
            torch.cuda.synchronize()
            start = time.perf_counter()
            act, _, audit = configure(agent, method, task["task_id"], 16, 0)
            action = act(obs, steps_left=6)
            torch.cuda.synchronize()
            seconds = time.perf_counter() - start
        _, _, _, infos = env.step_multiple(pp.denormalize_actions(action.reshape(30, 2)))
        result[method] = dict(seconds=seconds, orders=audit()["orders"], action=shared.digest(action),
                              success=bool(env.eval_state(goal, infos[-1]["state"])["success"]))
    dst = args.output / f"{task['task_id']}.json"
    tmp = dst.with_suffix(".tmp")
    tmp.write_text(json.dumps(result, allow_nan=False))
    tmp.replace(dst)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("output", type=Path)
    parser.add_argument("--confirm", action="store_true")
    parser.add_argument("--case", type=int)
    parser.add_argument("--deploy", action="store_true")
    for key in ("gpu", "slot", "slots"):
        parser.add_argument("--" + key, required=True, type=int)
    args = parser.parse_args()
    shared.configure_paths()
    card = next(g for g in probe()["gpus"] if g["index"] == args.gpu)
    with open(f"/tmp/pusht-{card['uuid']}.lock", "a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        assert next(g for g in probe()["gpus"] if g["uuid"] == card["uuid"])["idle"]
        os.environ["CUDA_VISIBLE_DEVICES"] = card["uuid"]
        run(args, card)
