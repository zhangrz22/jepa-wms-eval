"""Counterfactual Push-T replays. Instrumented runs are excluded from timing."""
import json
import os
from pathlib import Path
import sys

import numpy as np
import torch
from experiments.paired_eval import build_runtime, install_planner, prepare_obs, prepare_pusht_episode

root = Path(__file__).resolve().parents[2]
episodes = json.loads((root / "results/2026-12-14/evidence/manifests/pusht_dev21.json").read_text())
spec = json.loads((root / "experiments/configs/spectral300.json").read_text())
spec.update(dtype="fp32", cem_iters_max=5, handoff_elite_ratio=None, restart_plateau_ratio=0.)
rank, size = map(int, sys.argv[1:])
torch.set_float32_matmul_precision("highest")
torch.backends.cudnn.allow_tf32 = False
cfg, data, pre, model, env, agent, sdpa = build_runtime("dino-wm", torch.device("cuda:0"))
model.float().eval()


class Capture:
    sum_all_diffs = False

    def __init__(self, obj):
        self.obj = obj
        self.calls = []

    def __call__(self, z, a, **kw):
        cost = self.obj(z, a, **kw)
        self.calls.append((a.detach().clone(), cost.detach().flatten().clone()))
        return cost


def replay(a):
    env.update_env(b["env_info"])
    env.prepare(b["ep_seed"], b["init_state"], env_info=b["env_info"])
    env.set_max_steps(cfg.task_specification.max_episode_steps)
    act = pre.denormalize_actions(a.cpu().reshape(30, 2).clone())
    infos = env.step_multiple(act)[-1]
    states = np.array([info["state"] for info in infos])
    return dict(success=bool(env.eval_state(b["state_g"], states[-1])["success"]),
                xy=states[:, :5].tolist(), actions=np.asarray(act).tolist())


with torch.no_grad():
    for i in range(rank, len(episodes), size):
        ep = episodes[i]
        b = prepare_pusht_episode(cfg, data, pre, env, ep)
        p = install_planner(cfg, agent, model, spec, sdpa)
        p.reset_episode_state()
        agent.set_goal(prepare_obs(cfg.task_specification.obs, b["goal_obs"]))
        agent.local_gpu_generator.manual_seed(ep["plan_seed"])
        cap = Capture(p.objective)
        p.objective = cap
        action = agent.act(prepare_obs(cfg.task_specification.obs, b["init_obs"]), steps_left=6)
        calls = cap.calls
        assert [c.numel() for a, c in calls] == [300]*5 + [8]*12, [c.shape for a,c in calls]
        starts, c0 = calls[5]
        torch.testing.assert_close(starts[:, 0], calls[4][0][:, calls[4][1].topk(10, largest=False).indices].mean(1))
        torch.testing.assert_close(starts[:, 1], calls[4][0][:, calls[4][1].argmin()])
        scores = torch.stack([c for a,c in calls[5:-1]])
        it, path = divmod(int(scores.argmin()), 8)
        result = dict(i=i, goal=np.asarray(b["state_g"]).tolist(), start=np.asarray(b["init_state"]).tolist(),
                      scores=scores.tolist(), path=path, it=it, mean=replay(starts[:,0]),
                      best=replay(starts[:,1]), refined=replay(calls[5+it][0][:,path]),
                      checked=replay(action.reshape(6,10)))
        (Path(os.environ["JEPAWM_LOGS"]) / f"{i}.json").write_text(json.dumps(result, allow_nan=False))
        print("finished", i, flush=True)
