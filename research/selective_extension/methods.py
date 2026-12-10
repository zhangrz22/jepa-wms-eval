"""Selective FP16 continuations with the same exact elite update as reuse12."""
import torch
from tensordict import TensorDict
from policies import install


def select(pool, short, method, gen, keep):
    n = len(short)
    order = short.argsort()
    if method == "random":
        ranking = torch.randperm(n, device=pool.device, generator=gen)
    else:
        ranking = order
        if method in ("impact", "direction"):
            x = pool.transpose(0, 1).reshape(n, -1)
            x = (x-x.mean(0))/x.std(0).clamp_min(.01)
            elite = x[order[:10]]
            if method == "impact":
                # Replacement displacements in action and squared distance to the current elite mean.
                delta = x-elite[-1]
                variance_delta = (x-elite.mean(0)).square()-(elite[-1]-elite.mean(0)).square()
                influence = (delta.square().mean(1)+.25*variance_delta.square().mean(1)).sqrt()
                rank = order.argsort().float()
                priority = -rank/n + .25*influence.argsort().argsort().float()/n
                ranking = priority.argsort(descending=True)
            else:
                # Retain representatives of coarse net pushing directions.
                xy = pool.reshape(6,n,5,2).sum((0,2))
                bins = ((torch.atan2(xy[:,1],xy[:,0])+torch.pi)*4/torch.pi).long()%8
                ranked_bins = bins[order]
                idx = torch.arange(n,device=pool.device)
                first = idx.new_full((8,),n)
                first.scatter_reduce_(0,ranked_bins,idx,reduce="amin")
                priority = idx - (idx==first[ranked_bins]).long()*n
                ranking = order[priority.argsort()]
    # Always include the current mean and three carried elites; reserve 1/8 for exploration.
    mandatory = torch.arange(4,device=pool.device)
    ranked = ranking[ranking>=4]
    reserve = (keep-4)//8
    chosen = ranked[:keep-4-reserve]
    tail = ranked[keep-4-reserve:]
    extra = tail[torch.randperm(len(tail),device=pool.device,generator=gen)[:reserve]]
    return torch.cat([mandatory,chosen,extra])


def continue_prediction(module, states, pool, ix, depth):
    vis = states["visual"][-2:,ix].transpose(0,1)
    prop = states["proprio"][-2:,ix].transpose(0,1)
    encoded = module.encode_act(pool[:,ix].transpose(0,1))
    for h in range(depth,6):
        v,_,p = module.forward_pred(vis,encoded[:,h-1:h+1],prop)
        vis = torch.cat((vis[:,-1:],v[:,-1:]),1)
        prop = torch.cat((prop[:,-1:],p[:,-1:]),1)
    return TensorDict(dict(visual=vis[:,-1:].transpose(0,1),proprio=prop[:,-1:].transpose(0,1)))


def configure(agent, method, task, depth=2, fraction=.5):
    from boundary import configure as baseline
    if method == "reuse12":
        return baseline(agent,method,task,16,0)[0]
    planner = agent.planner
    exact = planner.cost_function
    module = agent.model.model
    assert agent.model.ctxt_window == 2 and agent.model.proprio_mode == "predict_proprio"
    assert not planner.objective.sum_all_diffs
    gen = torch.Generator(device="cuda").manual_seed(981000+task)
    cached = None

    def score(pool,z):
        nonlocal cached
        n = pool.shape[1]
        keep = max(20,round(n*fraction))
        with torch.autocast("cuda",dtype=torch.float16):
            if method == "horizon":
                # Screen all proposals at the same depth with matched predictor work.
                # The final elite correction still uses the true six-step objective.
                ix = torch.arange(n,device=pool.device)
                predicted = planner.unroll(z,pool[:round(depth+(6-depth)*fraction)])
            elif method == "uniform":
                count = round((depth*n+(6-depth)*keep)/6)
                ix = torch.cat([torch.arange(4,device=pool.device),
                                4+torch.randperm(n-4,device=pool.device,generator=gen)[:count-4]])
                predicted = planner.unroll(z,pool[:,ix].contiguous())
            else:
                states = planner.unroll(z,pool[:depth])
                with torch.autocast("cuda",enabled=False):
                    short = planner.objective(states.apply(lambda x:x[-1:].float()),pool[:depth])
                    ix = select(pool,short,method,gen,keep)
                predicted = continue_prediction(module, states, pool, ix, depth)
        approx = planner.objective(predicted.apply(lambda x:x.float()),pool[:,ix])
        order = ix[approx.argsort()]
        fresh = order[:14] if cached is None else order[(order<1)|(order>3)][:12]
        values = pool.new_full((n,),float("inf"))
        values[fresh] = exact(pool[:,fresh].contiguous(),z)
        if cached is not None:
            values[1:4] = cached
        cached = values[values.argsort()[:3]].clone()
        return values

    planner.cost_function = score
    install(planner,"icem",115000+task)
    planner.iterations = 16
    return agent.act
