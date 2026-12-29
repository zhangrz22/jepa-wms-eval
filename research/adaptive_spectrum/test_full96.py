"""Exercise both hybrid passes with a differentiable CPU objective."""
import json
from pathlib import Path

import torch
from experiments.hybrid_planner import HybridCEMAdamPlanner


def test_hybrid():
    root = Path(__file__).resolve().parents[2]
    spec = json.loads((root / "experiments/configs/spectral300.json").read_text())
    for restart in (False, True):
        streams = []
        for adaptive in (False, True):
            cfg = dict(spec, dtype="fp32", elite_spectrum=adaptive, cem_iters_min=3, cem_iters_max=3,
                       handoff_elite_min=4, restart_plateau_ratio=0.0001 if restart else 0.)
            calls = []

            def objective(pred, actions, keepdims):
                if actions.shape[1] == 300:
                    calls.append(actions.clone())
                return (actions-0.3).square().mean((0, 2)) + 1

            gen = torch.Generator().manual_seed(42)
            planner = HybridCEMAdamPlanner(unroll=lambda z, act_suffix: act_suffix, exp_cfg=cfg,
                                           action_dim=10, num_elites=10, horizon=6,
                                           local_generator=gen, num_act_stepped=6)
            planner.device = torch.device("cpu")
            planner.set_objective(objective)
            with torch.no_grad():
                result = planner.plan({"visual": torch.zeros(1)}, steps_left=6)
            meta = planner.last_plan_meta
            assert result.actions.isfinite().all()
            assert meta["did_restart"] == restart
            assert meta["cem_iters"] == len(calls) == 3+5*restart
            assert meta["feedback_updates"] == (2+4*restart)*adaptive
            streams.append((calls,gen.get_state()))
        assert torch.equal(streams[0][1], streams[1][1])
        for i in ([0,3] if restart else [0]):
            assert torch.equal(streams[0][0][i], streams[1][0][i])
            assert not torch.equal(streams[0][0][i+1], streams[1][0][i+1])


if __name__ == "__main__":
    test_hybrid()
