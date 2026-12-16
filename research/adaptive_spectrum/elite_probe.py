"""Four rounds of paired Push-T CEM, with common random numbers across arms."""
import json
from pathlib import Path
import sys
from time import perf_counter

import torch
from experiments.paired_eval import build_runtime, prepare_obs, prepare_pusht_episode, replay_pusht_action
from research.adaptive_spectrum.elite import update
from research.adaptive_spectrum.spectrum import prior, sample

ROOT = Path(__file__).resolve().parents[2]
ARMS = ["fixed", "elite", "shuffle"]


@torch.no_grad()
def run(slot, workers):
    episodes = json.loads((ROOT / "results/2026-12-14/evidence/manifests/pusht_dev21.json").read_text())
    cfg, data, pre, model, env, agent, _ = build_runtime("dino-wm", torch.device("cpu"))
    model.float().eval().requires_grad_(False)
    assert agent.planner.max_norms is None and model.action_dim == 10
    for ep in episodes[slot::workers]:
        i = ep["ep_id"]
        bundle = prepare_pusht_episode(cfg, data, pre, env, ep)
        obs = prepare_obs(cfg.task_specification.obs, bundle["init_obs"])
        agent.set_goal(prepare_obs(cfg.task_specification.obs, bundle["goal_obs"]))
        z = model.encode(obs.unsqueeze(0), act=True).detach()
        rng = torch.Generator().manual_seed(ep["plan_seed"])
        control = torch.Generator().manual_seed(ep["plan_seed"] + 1)
        mu = torch.zeros(6, 1, 10)
        states = {arm: (mu, torch.ones_like(mu), prior(30, mu.device)) for arm in ARMS}
        row = dict(ep=i, arms={arm: [] for arm in ARMS})
        for r in range(4):
            raw = torch.randn(6, 12, 10, generator=rng)
            perm = torch.randperm(11, generator=control)
            shift = (i + r) % 3
            for arm in (ARMS[shift:] + ARMS[:shift] if r else ["fixed"]):
                mean, std, power = states[arm]
                start = perf_counter()
                a = mean + std * sample(raw, power)
                a[:, 0] = mean[:, 0]
                scores = agent.objective(model.unroll(z, a.contiguous()), a).flatten()
                assert scores.shape == (12,) and torch.isfinite(scores).all()
                costs, ids = scores.topk(3, largest=False)
                best = a[:, ids]
                elapsed = perf_counter() - start
                for name in ([arm] if r else ARMS):
                    t = perf_counter()
                    nxt = power
                    if name != "fixed" and r < 3:
                        nxt = update(raw, scores, power, 3, perm if name == "shuffle" else None)
                    overhead = perf_counter()-t
                    states[name] = (best.mean(1, keepdim=True), best.std(1, keepdim=True), nxt)
                    row["arms"][name].append(dict(best=float(costs[0]), top3=float(costs.mean()),
                        dc=float(power[0]/30), seconds=elapsed+overhead, update_s=overhead))
                    if r == 3:
                        outcome = replay_pusht_action(cfg, pre, env, bundle, states[name][0][:, 0].clone())
                        row["arms"][name][-1]["replay"] = outcome
            print("stage", i, r, flush=True)
        print(json.dumps(row, allow_nan=False), flush=True)


if __name__ == "__main__":
    run(int(sys.argv[1]), int(sys.argv[2]))
