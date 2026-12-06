import sys
from pathlib import Path
import unittest
import numpy as np
import torch
from policies import install
sys.path.insert(0,str(Path(__file__).resolve().parents[2]/"jepa-wms"))
from evals.simu_env_planning.planning.planning.planner import CEMPlanner

class InterventionContract(unittest.TestCase):
    def run_policy(self,method):
        def rollout(z,actions=None,act_suffix=None):
            x=actions if actions is not None else act_suffix
            return x.cumsum(0)
        planner=CEMPlanner(rollout,iterations=30,num_samples=300,num_elites=10,horizon=6,action_dim=10,
                         num_act_stepped=6,local_generator=torch.Generator().manual_seed(42))
        planner.device=torch.device("cpu")
        planner.set_objective(lambda pred,act:pred[-1].square().mean(-1))
        exact_sizes=[]
        original=planner.cost_function
        def monitor(pool,z):
            exact_sizes.append(pool.size(1))
            return original(pool,z)
        planner.cost_function=monitor
        trace=install(planner,method,8)
        returned=planner.plan(torch.zeros(1)).actions
        out=trace()
        np.testing.assert_array_equal(returned.numpy(),out["means"][-1])
        self.assertEqual(sum(exact_sizes),sum(out["counts"]))
        return out
    def test_budget_and_prefix(self):
        dense=self.run_policy("dense")
        for name in ("window_1","window_6","window_11","window_21","window_1_ratio","window_21_ratio",
                     "early","late","uniform","adaptive","icem","icem_white"):
            with self.subTest(name=name):
                out=self.run_policy(name)
                self.assertEqual(sum(out["counts"]),7800 if name.startswith("window") else 4200)
                if name.startswith("window"):
                    start=int(name.split("_")[1])-1
                    np.testing.assert_array_equal(out["means"][:start],dense["means"][:start])
                    self.assertEqual(out["counts"][start:start+5],[60]*5)
                    self.assertEqual(out["elites"][start:start+5],[2 if name.endswith("ratio") else 10]*5)
                if name=="adaptive":
                    self.assertEqual(out["counts"].count(300),10)
if __name__=="__main__":
    torch.set_num_threads(1)
    unittest.main()
