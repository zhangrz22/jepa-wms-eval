"""Recreate each arm's lowest-cost action and replay it from the identical Push-T state."""
import json
from pathlib import Path
import sys
import torch
from experiments.paired_eval import build_runtime, prepare_pusht_episode, replay_pusht_action
from research.adaptive_spectrum.spectrum import prior, sample

root = Path(__file__).resolve().parents[2]
episodes = json.loads((root / "results/2026-12-14/evidence/manifests/pusht_dev21.json").read_text())
rows = [json.loads(line) for line in Path(sys.argv[1]).read_text().splitlines() if line.startswith('{"ep":')]
assert [r["ep"] for r in rows] == list(range(len(episodes)))
cfg, data, pre, model, env, agent, _ = build_runtime("dino-wm", torch.device("cpu"))
for i, (ep, row) in enumerate(zip(episodes, rows)):
    bundle = prepare_pusht_episode(cfg, data, pre, env, ep)
    raw = torch.randn(6, 16, model.action_dim, generator=torch.Generator().manual_seed(ep["plan_seed"]))
    raw[:, 0] = 0
    arms = {"fixed": prior(30, raw.device), "adaptive": torch.tensor(row["power"]),
            "other": torch.tensor(rows[i-1]["power"])}
    for name, power in arms.items():
        idx = torch.tensor(row[name]["scores"]).argmin()
        actions = sample(raw, power)[:, idx].clone()
        row[name]["replay"] = replay_pusht_action(cfg, pre, env, bundle, actions)
    print(json.dumps(row, allow_nan=False))
