"""Check exact allocation counts with brute force, including empty and tied strata."""
from collections import Counter
from itertools import combinations
import random
import unittest

from branch_transfer import allocation_counts


class AllocationTest(unittest.TestCase):
    def test_subsets(self):
        rng = random.Random(3017)
        for n in range(12):
            for _ in range(10):
                delta = [rng.choice([-1, 0, 1]) for _ in range(n)]
                for slots in range(n + 1):
                    expected = Counter(map(sum, combinations(delta, slots)))
                    self.assertEqual(allocation_counts(delta, slots), expected)


if __name__ == "__main__":
    unittest.main()
