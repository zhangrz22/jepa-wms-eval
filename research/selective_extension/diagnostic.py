"""Compare prefix policies on identical pools along original-precision iCEM paths."""
import numpy as np
import torch
from methods import continue_prediction, select
from policies import install


def configure(agent, task):
    planner = agent.planner
    unroll = planner.unroll
    objective = planner.objective
    records = {}

    def score(pool,z):
        r = sum(k.endswith("_exact") for k in records)
        prefix = f"r{r:02d}"
        pred = unroll(z,pool)
        exact = objective(pred,pool)
        elites = exact.argsort()[:10]
        del pred
        with torch.autocast("cuda",dtype=torch.float16):
            half = unroll(z,pool)
        context = half["visual"].shape[0] - pool.shape[0]
        assert context >= 1
        if r == 0:
            sample = pool[:,:8].contiguous()
            ix = torch.arange(8,device=pool.device)
            with torch.autocast("cuda",dtype=torch.float16):
                reference = unroll(z,sample)
                for depth in (2,3):
                    states = unroll(z,sample[:depth])
                    resumed = continue_prediction(agent.model.model,states,sample,ix,depth)
                    for key in ("visual","proprio"):
                        expected = reference[key][-1:].float()
                        actual = resumed[key].float()
                        records[f"d{depth}_{key}_max_error"] = (actual-expected).abs().max().cpu().numpy()
                        torch.testing.assert_close(actual,expected,rtol=.005,atol=.005)
        records[prefix+"_exact"] = exact.cpu().numpy()
        records[prefix+"_actions"] = pool.cpu().numpy()
        records[prefix+"_half"] = objective(half.apply(lambda x:x[-1:].float()),pool).cpu().numpy()
        for depth in (2,3):
            short = objective(half.apply(lambda x:x[context+depth-1:context+depth].float()),pool[:depth])
            records[f"{prefix}_d{depth}"] = short.cpu().numpy()
            for method in ("short","impact","direction","random"):
                gen = torch.Generator(device="cuda").manual_seed(911000+task*16+r)
                idx = select(pool,short,method,gen,round(pool.shape[1]/2))
                records[f"{prefix}_d{depth}_{method}"] = idx.cpu().numpy()
        records[prefix+"_elite"] = elites.cpu().numpy()
        return exact

    planner.cost_function = score
    install(planner,"icem",115000+task)
    planner.iterations = 16
    return agent.act,records
