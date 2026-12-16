"""CPU regression for fixed-budget CEM and the hybrid planner's noise convention."""
from types import SimpleNamespace

import torch

from evals.simu_env_planning.planning.planning.planner import CEMPlanner
from experiments.hybrid_planner import HybridCEMAdamPlanner
from research.optcem.agent import spectral_noise


def test_spectral():
    for width, horizon, rounds in [(10, 6, 30), (20, 6, 15), (20, 2, 15)]:
        for spectral in (False, True):
            batches = []
            gen = torch.Generator().manual_seed(17)
            ref = gen.clone_state()
            planner = CEMPlanner(lambda z, a: a, iterations=rounds, num_samples=300, num_elites=10,
                                 horizon=6, action_dim=width, local_generator=gen)
            planner.device = "cpu"
            planner.omit_diagnostics = True
            if spectral:
                planner.noise_transform = spectral_noise

            def score(pred, actions):
                batches.append(actions.clone())
                return pred.square().sum((0, 2))

            planner.set_objective(score)
            planner.plan(None, steps_left=horizon)
            assert len(batches) == rounds
            spec = {"cem_spectral_frames": 5} if spectral else {}
            hybrid = SimpleNamespace(exp_cfg=spec, action_dim=width, local_generator=ref)
            mean, std = torch.zeros(horizon, 1, width), torch.ones(horizon, 1, width)
            for batch in batches:
                noise = HybridCEMAdamPlanner._cem_noise(hybrid, horizon, 300, "cpu")
                expected = mean + std * noise
                expected[:, 0] = mean[:, 0]
                torch.testing.assert_close(batch, expected, rtol=0, atol=0)
                elite = batch[:, (-batch.square().sum((0, 2))).topk(10).indices]
                mean, std = elite.mean(1, keepdim=True), elite.std(1, keepdim=True)
            assert torch.equal(gen.get_state(), ref.get_state())
