import json
from pathlib import Path
from time import perf_counter
from research.adaptive_spectrum.spectrum import adaptive, prior, sample
import torch
from experiments.paired_eval import build_runtime, prepare_obs, prepare_pusht_episode

root = Path(__file__).resolve().parents[2]
episodes = json.loads((root / "results/2026-12-14/evidence/manifests/pusht_dev21.json").read_text())
cfg, data, pre, model, env, agent, _ = build_runtime("dino-wm", torch.device("cpu"))
model.float().eval().requires_grad_(False)

bank = []
for ep in episodes:
    bundle = prepare_pusht_episode(cfg, data, pre, env, ep)
    obs = prepare_obs(cfg.task_specification.obs, bundle["init_obs"])
    agent.set_goal(prepare_obs(cfg.task_specification.obs, bundle["goal_obs"]))
    z = model.encode(obs.unsqueeze(0), act=True).detach()
    start = perf_counter()
    a = torch.zeros(6, 1, model.action_dim, requires_grad=True)
    cost = agent.objective(model.unroll(z, a), a).flatten()
    g = torch.autograd.grad(cost.sum(), a)[0]
    power = adaptive(g)
    bank.append((z, agent.objective, power, perf_counter() - start, float(cost.detach())))
    print("gradient", ep["ep_id"], bank[-1][3], float(power[0]/30))

with torch.no_grad():
    for i, (z, objective, power, seconds, zero) in enumerate(bank):
        raw = torch.randn(6, 16, model.action_dim, generator=torch.Generator().manual_seed(episodes[i]["plan_seed"]))
        raw[:, 0] = 0
        arms = {"fixed": prior(30, raw.device), "adaptive": power, "other": bank[i-1][2]}
        row = dict(ep=i, zero=zero, grad_s=seconds, power=power.tolist())
        for name in list(arms)[i%3:] + list(arms)[:i%3]:
            start = perf_counter()
            a = sample(raw, arms[name]).contiguous()
            scores = objective(model.unroll(z, a), a).flatten()
            assert abs(float(scores[0])-zero) < 1e-4
            row[name] = dict(seconds=perf_counter()-start, best=float(scores.min()),
                             top3=float(scores.topk(3, largest=False).values.mean()), scores=scores.tolist())
        print(json.dumps(row, allow_nan=False))
