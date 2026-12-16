import numpy as np
import torch
from evals.simu_env_planning.planning.planning.planner import MPPIPlanner


def test_mppi():
    for rounds, width, step in [(30, 10, 6), (15, 20, 3)]:
        trials = []
        for lean in (False, True):
            np.random.seed(17)
            calls = []

            def unroll(z, act_suffix):
                calls.append(act_suffix.shape[1])
                return act_suffix

            planner = MPPIPlanner(unroll, iterations=rounds, num_samples=300, num_elites=10, action_dim=width,
                                  num_act_stepped=step, horizon=6, local_generator=torch.Generator().manual_seed(37))
            planner.device = 'cpu'
            planner.omit_diagnostics = lean
            planner.set_objective(lambda p, a: p.square().mean((0, 2)))
            result = planner.plan(None, steps_left=6, eval_mode=True)
            assert calls == ([300] if lean else [300, 1])*rounds
            assert result.actions.shape == (step, width)
            trials.append(result.actions)
        assert torch.equal(*trials)


if __name__ == "__main__":
    test_mppi()
