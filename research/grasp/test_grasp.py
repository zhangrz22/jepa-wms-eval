import unittest
from types import SimpleNamespace

import torch
from tensordict import TensorDict

from evals.simu_env_planning.planning.planning.grasp import GRASPPlanner, visual


class Toy(torch.nn.Module):
    action_dim = 1

    def unroll(self, context, actions):
        x = visual(context)[:, -1]
        history = [x]
        for a in actions:
            x = x + a.reshape(-1, 1, 1, 1, 1) + context["proprio"][:, -1, 0, 0].view(-1, 1, 1, 1, 1)
            history.append(x)
        return torch.stack(history)


class TestGRASP(unittest.TestCase):
    def setUp(self):
        cfg = SimpleNamespace(horizon=6, num_act_stepped=3, opt_steps=4, gd_interval=2, gd_opt_steps=2,
                              lr_s=.001, lr_a=.02, gd_lr=.1, init_noise_scale=.1, min_noise_scale=0.,
                              init_goal_weight=5., min_goal_weight=0.)
        self.planner = GRASPPlanner(Toy(), cfg, torch.Generator().manual_seed(1))
        self.z = TensorDict({"visual": torch.zeros(1, 1, 1, 2, 2, 3), "proprio": torch.ones(1, 1, 1, 1)})
        self.goal = torch.ones_like(visual(self.z)[:, -1])
        self.planner.objective = SimpleNamespace(target_enc=self.goal[:, None])

    def test_parallel_matches_serial(self):
        s = torch.randn(5, 1, 2, 2, 3, requires_grad=True)
        a = torch.randn(6, 1, requires_grad=True)
        loss = self.planner.lifted_loss(self.z, s, a, self.goal, 2.)
        path = torch.cat([visual(self.z)[:, -1], s, self.goal])
        serial = 0
        for t in range(6):
            pred = path[t].detach() + a[t] + 1
            serial += (pred - path[t+1]).square().mean() + 2 * (pred - self.goal).square().mean()
        torch.testing.assert_close(loss, serial)
        torch.testing.assert_close(torch.autograd.grad(loss, (s, a)), torch.autograd.grad(serial, (s, a)))

    @torch.no_grad()
    def test_short_horizon(self):
        for length in (1, 2, 6):
            result = self.planner.plan(self.z, steps_left=length)
            self.assertEqual(result.actions.shape, (min(3, length), 1))
            self.assertFalse(result.actions.requires_grad)


if __name__ == "__main__":
    unittest.main()
