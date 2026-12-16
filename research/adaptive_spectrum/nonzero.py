"""Same episodes and random innovations as probe.py, with the prior DC held fixed."""
import json
from pathlib import Path
import sys
from time import perf_counter
import torch
from experiments.paired_eval import build_runtime, prepare_obs, prepare_pusht_episode, replay_pusht_action
from research.adaptive_spectrum.spectrum import keep_dc, sample

root = Path(__file__).resolve().parents[2]
episodes = json.loads((root / "results/2026-12-14/evidence/manifests/pusht_dev21.json").read_text())
log = Path(sys.argv[1]).resolve()
cfg, data, pre, model, env, agent, _ = build_runtime("dino-wm", torch.device("cpu"))
model.float().eval().requires_grad_(False)
with torch.no_grad():
    for i, ep in enumerate(episodes):
        from time import sleep
        for _ in range(120):
            lines = [line for line in log.read_text().splitlines(keepends=True)
                     if line.startswith('{"ep":') and line.endswith("\n")]
            if len(lines) > i:
                break
            sleep(1)
        row = json.loads(lines[i])
        assert row["ep"] == i
        bundle = prepare_pusht_episode(cfg, data, pre, env, ep)
        obs = prepare_obs(cfg.task_specification.obs, bundle["init_obs"])
        agent.set_goal(prepare_obs(cfg.task_specification.obs, bundle["goal_obs"]))
        z = model.encode(obs.unsqueeze(0), act=True).detach()
        raw = torch.randn(6, 16, model.action_dim, generator=torch.Generator().manual_seed(ep["plan_seed"]))
        raw[:, 0] = 0
        start = perf_counter()
        power = keep_dc(torch.tensor(row["power"]), 30)
        a = sample(raw, power).contiguous()
        scores = agent.objective(model.unroll(z, a), a).flatten()
        elapsed = perf_counter() - start
        assert abs(float(scores[0])-row["zero"]) < 1e-4
        replay = replay_pusht_action(cfg, pre, env, bundle, a[:, scores.argmin()].clone())
        print(json.dumps(dict(ep=i, scores=scores.tolist(), best=float(scores.min()), seconds=elapsed,
                              top3=float(scores.topk(3, largest=False).values.mean()), replay=replay)))
