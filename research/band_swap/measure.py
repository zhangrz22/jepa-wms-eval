"""Score reciprocal frequency-band swaps and replay every candidate from its original start."""
import argparse
import fcntl
import json
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.fft import dct, idct

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "pusht_recovery"))
import run as shared
from pusht_gpu_utils import probe

BANDS = (slice(0, 3), slice(3, 10), slice(10, 30))


def exchanges(parents):
    coeff = dct(parents, axis=-2, norm="ortho")
    variants = [parents]
    for band in BANDS:
        hybrid = coeff.copy()
        hybrid[:, :, band] = coeff[:, ::-1, band]
        variants.append(idct(hybrid, axis=-2, norm="ortho"))
    return np.stack(variants, axis=1)


def measure(args):
    import torch
    from app.plan_common.datasets.pusht_dset import ACTION_MEAN, ACTION_STD
    from evals.simu_env_planning.envs.init import make_env
    from evals.simu_env_planning.envs.pusht_env.pusht_env import PushTEnv
    from evals.simu_env_planning.planning.gc_agent import GC_Agent

    torch.set_num_threads(1)
    cfg, ds, pp, model = shared.load_model("train")
    tasks = json.loads((HERE.parent / "pusht_recovery/development.json").read_text())["tasks"]
    env = make_env(cfg)
    physics = PushTEnv(with_velocity=True, with_target=True)
    physics._render_frame = lambda *a, **kw: None
    data = Path(os.environ["JEPAWM_DSET"]) / "pusht_noise/train"
    states, vel = [torch.load(data / f"{key}.pth").float() for key in ("states", "velocities")]
    for task in tasks[args.slot::args.slots]:
        i = task["task_id"]
        target_file = args.output / f"task_{i:04}.csv"
        if target_file.exists():
            continue
        base = args.capture / f"task_{i:04}"
        saved = json.loads((base / "result.json").read_text())
        pool = np.load(base / "pools.npz")
        cfg.local_seed = task["planning_seed"]
        agent = GC_Agent(cfg, model, ds, pp)
        obs, target, goal = shared.prepare_task(cfg, ds, agent, env, task)
        assert shared.digest(obs["visual"]) == saved["initial_frame_sha256"]
        assert shared.digest(target["visual"]) == saved["goal_frame_sha256"]
        np.testing.assert_allclose(goal, saved["goal_state"])
        pos = (task["trajectory_id"], task["offset"])
        start = torch.cat([states[pos], vel[pos]]).numpy()
        actions, costs = pool["actions"], pool["costs"]
        rows = []
        with torch.inference_mode():
            agent.set_goal(target)
            z = model.encode(obs.to(cfg.device).unsqueeze(0), act=True)
            for r in (0, 4, 9, 19):
                indices = np.random.default_rng(80000 + 30*i+r).permutation(np.argsort(costs[r])[:32]).reshape(16, 2)
                indices = np.take_along_axis(indices, np.argsort(costs[r][indices], axis=1), axis=1)
                candidates = exchanges(actions[r][indices].reshape(16, 2, 30, 2))
                flat = candidates.reshape(-1, 6, 10)
                tensor = torch.as_tensor(flat, device=cfg.device).transpose(0, 1).contiguous()
                scores = agent.planner.cost_function(tensor, z).cpu().numpy().reshape(16, 4, 2)
                np.testing.assert_allclose(scores[:, 0], costs[r][indices], atol=1e-4, rtol=1e-4)
                physical = (torch.from_numpy(flat.reshape(-1,30,2))*ACTION_STD+ACTION_MEAN).numpy()
                for idx, seq in enumerate(physical):
                    pair, variant, side = np.unravel_index(idx, scores.shape)
                    physics.seed(task["environment_seed"])
                    physics.reset_to_state = start
                    physics.reset()
                    for a in seq:
                        _, _, _, info = physics.step(a)
                    delta = np.asarray(goal) - info["state"]
                    position = np.linalg.norm(delta[:4])
                    angle = abs((delta[4] + np.pi) % (2*np.pi) - np.pi)
                    error = max(position/20, angle/(np.pi/9))
                    rows.append(dict(task=i,round=r+1,pair=pair,band=variant-1,side=side,
                                     parent=int(indices[pair, side]),cost=scores[pair,variant,side],
                                     error=error,success=int(error<1)))
        tmp = target_file.with_suffix(".tmp")
        pd.DataFrame(rows).to_csv(tmp,index=False)
        tmp.replace(target_file)
        print("completed", i, flush=True)
    physics.close()
    env.close()


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    for name in ("capture","output"):
        p.add_argument(name,type=Path)
    for name in ("gpu","slot","slots"):
        p.add_argument("--"+name,type=int,required=True)
    a = p.parse_args()
    shared.configure_paths()
    gpu = next(g for g in probe()["gpus"] if g["index"] == a.gpu)
    with open(f"/tmp/pusht-{gpu['uuid']}.lock","a") as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        assert next(g for g in probe()["gpus"] if g["index"]==a.gpu)["idle"]
        os.environ["CUDA_VISIBLE_DEVICES"]=gpu["uuid"]
        a.output.mkdir(exist_ok=True,parents=True)
        measure(a)
