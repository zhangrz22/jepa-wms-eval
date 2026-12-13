"""Instance-local interventions around the existing colored iCEM implementation."""
import numpy as np
import torch
from tensordict import TensorDict
if __package__:
    from research.cem_interventions.policies import install
else:
    from policies import install


class StopDecision(Exception):
    pass


def configure(agent, method, task, limit):
    planner = agent.planner
    original = planner.cost_function
    unroll = planner.unroll
    objective = planner.objective
    previous = incumbent = None
    calls = steps = stale = 0
    generator = np.random.default_rng(66100 + task)
    prefix = method in ("diverge", "random_depth")
    if prefix:
        assert agent.model.ctxt_window == 2 and not objective.sum_all_diffs
        assert agent.model.proprio_mode == "predict_proprio"

    def exchange(pool):
        if method == "exchange" and previous is not None:
            # Update the proposal itself so elite fitting sees the scored hybrid.
            pairs = previous[:, :8].transpose(0,1).reshape(8,30,2)
            t = torch.arange(30,device=pool.device)+.5
            k = torch.arange(3,device=pool.device)[:,None]
            basis = torch.cos(torch.pi*k*t/30)*(2/30)**.5
            basis[0] /= 2**.5
            low = (basis.T @ (basis @ pairs))
            hybrid = pairs + low.reshape(4,2,30,2).flip(1).reshape_as(low)-low
            pool[:,-8:] = hybrid.reshape(8,6,10).transpose(0,1)
    def spectral_filter(weights, freq):
        # Target PSD exponent 3 (smoother), 2 (reference), or 1 (finer).
        if method=="scheduled":
            beta = (3.,2.,1.)[min(calls//10,2)]
        elif method=="reverse":
            beta = (1.,2.,3.)[min(calls//10,2)]
        elif previous is None:
            beta = 2.
        else:
            # Compare normalized high-frequency energy of the elite residuals
            # with that of the proposals from which those elites were selected.
            beta = 1. if ratio > 1.1 else 3. if ratio < .9 else 2.
        return freq.pow(-beta/2)
    def high_fraction(pool):
        seq = pool.transpose(0,1).reshape(-1,30,2)
        spectrum = torch.fft.rfft(seq-seq.mean(0),dim=1).abs().square()
        return spectrum[:,4:].sum()/spectrum.sum().clamp_min(1e-12)
    ratio = 1.
    def score(pool,z):
        nonlocal calls, steps, previous, incumbent, stale, ratio
        n = pool.shape[1]
        if method=="uniform_work":
            # Same per-round step budget as prefix screening, rounded to a full rollout.
            keep = round((2*n+4*(4+(n-4)//2))/6)
            ix = np.r_[np.arange(4),generator.choice(np.arange(4,n),keep-4,replace=False)]
            values = pool.new_full((n,),float("inf"))
            values[ix] = original(pool[:,ix].contiguous(),z)
            steps += 6*keep
        elif prefix:
            states = unroll(z,pool[:2])
            m = (n-4)//2
            perm = generator.permutation(np.arange(4,n))
            reserve = perm[:m//2]
            others = perm[m//2:]
            if method=="diverge":
                action = pool[:2].transpose(0,1).reshape(n,-1)
                neighbors = torch.cdist(action,action)
                neighbors.fill_diagonal_(float("inf"))
                near = neighbors.argmin(1)
                vis = states["visual"][-1].reshape(n,-1)
                gap = (vis-vis[near]).square().mean(1)
                keys = torch.as_tensor(others,device=pool.device)
                chosen = keys[gap[keys].topk(m-len(reserve)).indices]
            else:
                chosen = torch.as_tensor(others[:m-len(reserve)],device=pool.device)
            ix = torch.cat([torch.as_tensor(np.r_[np.arange(4),reserve],device=pool.device), chosen])
            # Continue with the released two-frame context and its aligned action history.
            module = agent.model.model
            vis = states["visual"][-2:,ix].transpose(0,1)
            prop = states["proprio"][-2:,ix].transpose(0,1)
            encoded = module.encode_act(pool[:,ix].transpose(0,1))
            for h in range(2,6):
                video, _, proprio = module.forward_pred(vis,encoded[:,h-1:h+1],prop)
                vis = torch.cat([vis[:,-1:],video[:,-1:]],dim=1)
                prop = torch.cat([prop[:,-1:],proprio[:,-1:]],dim=1)
            tail = TensorDict({"visual":vis[:,-1:].transpose(0,1),"proprio":prop[:,-1:].transpose(0,1)})
            values = pool.new_full((n,),float("inf"))
            values[ix] = objective(tail,pool[:,ix])
            steps += 2*n+4*len(ix)
            if calls==0:
                audit_inputs.append((pool[:,ix[:2]].clone(),z,values[ix[:2]].clone()))
        else:
            values = original(pool,z)
            steps += 6*n
        calls += 1
        if method in ("exchange","spectrum"):
            previous = pool[:,values.argsort()[:10]].clone()
        if method=="spectrum":
            ratio = float(high_fraction(previous)/high_fraction(pool).clamp_min(1e-12))
        if method=="stop" and calls>=8 and calls%4==0:
            best = pool[:,values.argmin()].clone()
            if incumbent is None:
                incumbent = best
            else:
                perturb = torch.as_tensor(generator.normal(0,.05,(6,3,10)),device=pool.device,dtype=pool.dtype)
                checks = original(torch.cat([best[:,None]+perturb,incumbent[:,None]+perturb],dim=1),z)
                steps += 36
                if (checks[:3]<checks[3:]-.01*checks[3:].abs()).sum().item()>=2:
                    incumbent, stale = best, 0
                else:
                    stale += 1
                if stale>=2:
                    raise StopDecision
        return values
    audit_inputs = []
    planner.cost_function = score
    filter_fn = spectral_filter if method in ("spectrum","scheduled","reverse") else None
    install(planner,"icem",115000+task, exchange if method=="exchange" else None, filter_fn)
    planner.iterations = limit
    original_act = agent.act
    def act(obs,steps_left):
        try:
            return original_act(obs,steps_left=steps_left)
        except StopDecision:
            return incumbent.cpu()
    def audit():
        for pool,z,expected in audit_inputs:
            torch.testing.assert_close(original(pool,z),expected,atol=1e-4,rtol=1e-4)
    return act, lambda:(calls,steps),audit
