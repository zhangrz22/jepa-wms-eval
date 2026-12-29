from types import SimpleNamespace

import torch

from research.optcem.cem_gd import plan, refine, shifted


def test_cem_gd():
    p = SimpleNamespace(horizon=6, action_dim=10, device="cpu", num_act_stepped=3,
                        local_generator=torch.Generator().manual_seed(9), cemgd_previous=None,
                        max_norms=[0.4], max_norm_dims=[list(range(10))],
                        unroll=lambda z, x: x, objective=lambda z, x, keepdims: (x-0.6).square().sum((0, 2)))
    for left, budget in [(20, 15000), (17, 50), (2, 50)]:
        result = plan(p, None, left)
        assert result.actions.shape == (min(left,3), 10)
        assert result.actions.abs().max() <= 0.4
        assert p.cemgd_stats["cem_candidates"] == budget
        assert p.cemgd_stats["final_cost"] < p.cemgd_stats["first_cost"]
        assert p.cemgd_stats["accepted"] == 10
    torch.testing.assert_close(shifted(torch.arange(6), 3, 6), torch.tensor([3,4,5,5,5,5]))
    with torch.no_grad():
        x, costs, trials, accepted = refine(lambda a: 150*a.square(), torch.ones(1), torch.tensor(10.))
        assert trials > accepted and (costs.diff() <= 0).all()
        _, _, trials, accepted = refine(lambda a: a.square(), torch.zeros(1), torch.tensor(1.))
        assert (trials, accepted) == (8, 0)


if __name__ == "__main__":
    test_cem_gd()
    print("Passed CEM-GD budget, projection, warm start, line search and termination checks.")
