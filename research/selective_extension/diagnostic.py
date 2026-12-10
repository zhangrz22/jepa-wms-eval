"""Compare prefix policies on identical pools along original-precision iCEM paths."""
import numpy as np
import torch
from methods import select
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
        with torch.autocast("cuda",dtype=torch.float16):
            half = unroll(z,pool)
        records[prefix+"_exact"] = exact.cpu().numpy()
        records[prefix+"_actions"] = pool.cpu().numpy()
        records[prefix+"_half"] = objective(half.apply(lambda x:x[-1:].float()),pool).cpu().numpy()
        for depth in (2,3):
            short = objective(half.apply(lambda x:x[depth:depth+1].float()),pool[:depth])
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
