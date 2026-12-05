"""Check matched candidate budgets and the full-fidelity prefixes on CPU."""
import unittest
from types import SimpleNamespace

import torch
from screen import install


class CandidateBudgetTest(unittest.TestCase):
    def test_queries_and_reported_costs(self):
        arms = {
            "dct": [300] + [60] * 29,
            "early_dc": [300] * 10 + [60] * 20,
            "late_random": [300] + [60] * 20 + [300] * 9,
            "late_dc": [300] + [60] * 20 + [300] * 9,
            "early_random": [300] * 10 + [60] * 20,
            "uniform140": [140] * 30,
        }
        for name, sizes in arms.items():
            with self.subTest(name=name):
                rng = torch.Generator().manual_seed(3)
                calls = []

                def exact(pool, initial):
                    calls.append(pool.shape[1])
                    return pool[-1].square().sum(-1)

                planner = SimpleNamespace(cost_function=exact)
                install(planner, name, 42)
                for expected in sizes:
                    pool = torch.randn(6, 300, 10, generator=rng)
                    calls.clear()
                    scores = planner.cost_function(pool, None)
                    finite = scores.isfinite()
                    self.assertEqual(expected, int(finite.sum()))
                    self.assertEqual(expected, sum(calls))
                    torch.testing.assert_close(scores[finite], pool[-1].square().sum(-1)[finite])


if __name__ == "__main__":
    unittest.main()
