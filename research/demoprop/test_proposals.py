"""CPU checks for demonstration retrieval and the two CEM injection paths."""
import unittest
from types import SimpleNamespace

import torch

from evals.simu_env_planning.planning.demoprop import DemoIndex
from evals.simu_env_planning.planning.planning.planner import CEMPlanner


class DemoTests(unittest.TestCase):
    def test_maze_excludes_validation_windows(self):
        time = torch.arange(64).expand(8, -1) + 100 * torch.arange(8)[:, None]
        dataset = SimpleNamespace(
            actions=time[..., None].float(),
            proprios=time[..., None].expand(-1, -1, 4).float(),
            proprio_mean=0., proprio_std=1., indices=[0, 1], seq_lengths=torch.full((8,), 64),
        )
        index = DemoIndex(torch.device("cpu"), "maze", dataset)
        self.assertEqual(len(index.windows), 6 * 17)
        self.assertGreaterEqual(index.windows.min(), 200)
        pos = dataset.proprios[3]
        best = index.retrieve(pos[4], pos[34], count=1)
        torch.testing.assert_close(best.reshape(-1), time[3, 4:34].float())

    def setUp(self):
        self.pools = []
        self.planner = CEMPlanner(
            unroll=None, action_dim=2, iterations=2, num_samples=150,
            horizon=6, num_act_stepped=3, num_elites=10,
            local_generator=torch.Generator().manual_seed(7),
        )
        self.planner.device = torch.device("cpu")
        self.planner.omit_diagnostics = True
        self.planner.proposals = torch.arange(100).float()[None, :, None].expand(6, -1, 2).contiguous()

        def score(actions, target):
            self.pools.append(actions.clone())
            return (actions - target).square().mean((0, 2))

        self.planner.cost_function = score

    def test_restrict_scores_once(self):
        self.planner.restrict = True
        result = self.planner.plan(31., steps_left=2)
        self.assertEqual(len(self.pools), 1)
        torch.testing.assert_close(self.pools[0], self.planner.proposals[:2])
        torch.testing.assert_close(result.actions, self.planner.proposals[:2, 31])

    def test_warm_seeds_only_the_first_round(self):
        self.planner.restrict = False
        self.planner.plan(31., steps_left=2)
        self.assertEqual(len(self.pools), 2)
        torch.testing.assert_close(self.pools[0][:, -100:], self.planner.proposals[:2])
        self.assertFalse(self.pools[0][:, 0].any())
        self.assertFalse(torch.equal(self.pools[1][:, -100:], self.planner.proposals[:2]))
