import unittest

import torch

from evals.simu_env_planning.planning.planning.icem import ICEMPlanner, population_sizes


class ICEMTests(unittest.TestCase):
    def setUp(self):
        self.scored = []
        self.planner = ICEMPlanner(
            frame_pack=5, noise_beta=2, factor_decrease_num=1.25, fraction_elites_reused=.3,
            alpha=.1, unroll=None, iterations=4, num_samples=30, num_elites=10, action_dim=10,
            horizon=6, num_act_stepped=3, local_generator=torch.Generator().manual_seed(123),
            bounds=(torch.full((10,), -.7), torch.full((10,), .7)),
        )
        self.planner.device = torch.device("cpu")

        def score(pool, obs):
            self.scored.append(pool.clone())
            return (pool - obs).square().mean((0, 2))

        self.planner.cost_function = score

    def test_elite_cache_and_shift(self):
        result = self.planner.plan(.4)
        self.assertEqual(self.planner.counts, [30, 24, 20, 20])
        self.assertEqual(len(self.scored), 4)
        self.assertTrue((result.losses.diff(dim=0) <= 0).all())
        pool = torch.cat(self.scored, dim=1)
        best = (pool - .4).square().mean((0, 2)).argmin()
        torch.testing.assert_close(result.actions, pool[:3, best])
        self.assertTrue(pool.abs().max() <= .7)
        shifted = self.planner.shifted.clone()
        self.planner.plan(-.5)
        self.assertEqual(self.planner.counts[0], 33)
        torch.testing.assert_close(self.scored[4][:3, -3:], shifted)
        self.planner.reset()
        self.assertIsNone(self.planner.shifted)
        self.assertIsNone(self.planner.tail)
        self.assertEqual(self.planner.plan(.2, steps_left=1).actions.shape, (1, 10))
        self.assertEqual(self.planner.counts[0], 30)

    def test_reproducible_correlated_noise(self):
        self.planner.plan(.1)
        first = self.scored[0]
        self.planner.reset()
        self.planner.local_generator.manual_seed(123)
        self.planner.plan(.1)
        torch.testing.assert_close(self.scored[4], first)
        physical = first.transpose(0, 1).reshape(30, 30, 2)
        self.assertGreater(float((physical[:, :-1] * physical[:, 1:]).mean()), .05)

    def test_fast_profile(self):
        from pathlib import Path
        import yaml

        cfg = yaml.safe_load(Path(__file__).with_name("fast.yaml").read_text())
        counts = population_sizes(cfg["num_samples"], cfg["iterations"], cfg["num_elites"], cfg["factor_decrease_num"])
        self.assertEqual(counts, [150, 100, 66, 44, 29, 20, 20, 20])
        self.assertEqual(sum(counts), 449)
        cfg = yaml.safe_load(Path(__file__).with_name("balanced.yaml").read_text())
        sizes = population_sizes(cfg["num_samples"], cfg["iterations"], cfg["num_elites"], cfg["factor_decrease_num"])
        self.assertEqual(sum(sizes), 994)

    def test_chunking_keeps_the_same_elites_and_counts(self):
        full = self.planner.plan(.4)
        counts = self.planner.counts
        self.planner.reset_episode_state()
        self.planner.local_generator.manual_seed(123)
        self.planner.eval_chunk_size = 7
        chunks = self.planner.plan(.4)
        torch.testing.assert_close(chunks.actions, full.actions)
        torch.testing.assert_close(chunks.losses, full.losses)
        self.assertEqual(self.planner.counts, counts)
        self.assertEqual(self.planner.last_plan_meta["total_candidates"], sum(counts))
        self.assertEqual(self.planner.last_plan_meta["cached_candidates"], 3 * (len(counts) - 1))

    def test_population_floor(self):
        counts = population_sizes(300, 30, 10, 1.25)
        self.assertEqual(counts[:4], [300, 240, 192, 153])
        self.assertEqual(min(counts), 20)


if __name__ == "__main__":
    unittest.main()
