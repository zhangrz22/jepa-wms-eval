"""Local scoring variants; original candidate generation, elite fit and execution."""
import torch
from policies import install


def configure(agent, method, task, limit):
    planner = agent.planner
    original = planner.cost_function
    retained_actions = retained_values = None
    rounds = reference = half = hits = 0

    def score(pool, z):
        nonlocal retained_values, retained_actions, rounds, reference, half, hits
        n = pool.shape[1]
        rounds += 1
        if method == "cache" and retained_values is not None:
            # iCEM always places the same three elites at slots 1:4.
            if not torch.equal(pool[:,1:4], retained_actions):
                raise RuntimeError("Elite actions differ from cached inputs")
            fresh = torch.cat([pool[:,:1],pool[:,4:]],dim=1).contiguous()
            vals = original(fresh,z)
            values = torch.cat([vals[:1],retained_values,vals[1:]])
            hits += 3
            reference += n-3
        elif method in ("fp16","rerank"):
            with torch.autocast(device_type="cuda",dtype=torch.float16):
                predicted = planner.unroll(z,pool)
            predicted = predicted.apply(lambda x:x.float())
            values = planner.objective(predicted,pool)
            half += n
            if method=="rerank":
                idx = values.argsort()[:20]
                checked = original(pool[:,idx].contiguous(),z)
                values = values.new_full((n,),float("inf"))
                values[idx] = checked
                reference += len(idx)
        else:
            values = original(pool,z)
            reference += n
        if method=="cache":
            ix=values.argsort()[:3]
            retained_values=values[ix].clone()
            retained_actions=pool[:,ix].clone()
        return values
    planner.cost_function=score
    install(planner,"icem",115000+task)
    planner.iterations=limit
    def audit():
        assert rounds==16 and half+reference+hits==(3069+320 if method=="rerank" else 3069)
    return agent.act,lambda:(rounds,6*(reference+half)),audit
