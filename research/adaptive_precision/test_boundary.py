import unittest

import numpy as np

from boundary import components


class BoundarySelection(unittest.TestCase):
    def test_ambiguous_cutoff_and_isolated_ranks(self):
        scores=np.arange(30,dtype=float)
        self.assertEqual(components(scores,0.),[])
        scores[10:13]=9.00001
        self.assertEqual(components(scores,.0001),[(9,13)])
        self.assertEqual(components(np.zeros(40),.1),[(0,40)])

    def test_known_error_radius_recovers_exact_order(self):
        rng=np.random.default_rng(2393)
        for _ in range(1000):
            approx=np.sort(rng.uniform(0,1,100))
            radius=rng.uniform(0,.025)
            exact=approx+rng.uniform(-radius,radius,len(approx))
            order=np.arange(len(approx))
            for start,end in components(approx,radius/(approx[29]-approx[0])):
                order[start:end]=start+np.argsort(exact[start:end])
            np.testing.assert_array_equal(order[:10],np.argsort(exact)[:10])


if __name__=="__main__":
    unittest.main()
