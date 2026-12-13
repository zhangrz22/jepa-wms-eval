"""Install an experimental scoring policy on an individual planner instance."""
import numpy as np
import torch


def temporal_noise(raw, *, white=False, filter_spectrum=None):
    """Color [candidate, physical step, coordinate] innovations with unit marginal variance."""
    steps = raw.shape[1]
    freq = torch.fft.rfftfreq(steps, device=raw.device).clamp_min(1 / steps)
    weights = torch.ones_like(freq) if white else freq.pow(-1.)
    if filter_spectrum is not None:
        weights = filter_spectrum(weights, freq)
    energy = weights[0]**2 + weights[-1]**2 + 2 * (weights[1:-1]**2).sum()
    if steps % 2:
        energy += weights[-1]**2
    spectrum = torch.fft.rfft(raw, dim=1) * weights[None, :, None]
    return torch.fft.irfft(spectrum, n=steps, dim=1) * (steps / energy).sqrt()


def install(planner, name, seed, transform_proposals=None, filter_spectrum=None):
    icem=name in {"icem","icem_white"}
    exact=planner.cost_function
    rng=np.random.default_rng(seed)
    means=[]; sizes=[]; elite_sizes=[]; disagreements=[]
    current_mean=None; current_std=None; elites=None; best=None
    pop=np.maximum(20,np.rint(300*.945**np.arange(30))).astype(int)
    pop=np.floor(pop*4200/pop.sum()).astype(int)
    pop[:4200-pop.sum()]+=1
    def score(pool,z):
        nonlocal current_mean,current_std,elites,best
        r=len(sizes)+1
        n=pool.shape[1]
        mu=pool[:,0].clone()
        if current_mean is None:
            current_mean=mu
            current_std=torch.ones_like(mu)*planner.var_scale
        start=int(name.split("_")[1]) if name.startswith("window_") else None
        count=n
        k=10
        score_gap=None
        if start is not None and start<=r<start+5:
            count=60
            if name.endswith("_ratio"): k=2
        elif name=="early": count=n if r<=10 else 60
        elif name=="late": count=n if r==1 or r>=22 else 60
        elif name=="uniform": count=140
        if icem:
            # Process physical time, including the five sub-actions in each model step.
            count=int(pop[r-1])
            raw=torch.randn(count,30,2,device=pool.device,generator=planner.local_generator)
            noise=temporal_noise(raw,white=name=="icem_white",filter_spectrum=filter_spectrum)
            actions=current_mean[:,None]+current_std[:,None]*noise.reshape(count,6,10).transpose(0,1)
            actions[:,0]=current_mean
            if elites is not None:
                actions[:,1:4]=elites[:,:3]
            if transform_proposals is not None:
                transform_proposals(actions)
            pool[:,:count]=actions
            values=exact(pool[:,:count].contiguous(),z)
            ix=values.argsort()[:10]
            elites=actions[:,ix].clone()
            best=elites[:,0].clone()
            current_mean=.1*current_mean+.9*elites.mean(1)
            current_std=.1*current_std+.9*elites.std(1)
            result=values.new_full((n,),float("inf"))
            result[:count]=values
        elif name=="adaptive":
            perm=rng.permutation(n)
            idx=torch.as_tensor(perm[:60],device=pool.device)
            v=exact(pool.index_select(1,idx),z)
            a=pool[:,idx[:30][v[:30].argsort()[:3]]].mean(1)
            b=pool[:,idx[30:][v[30:].argsort()[:3]]].mean(1)
            scale=pool.std(1).clamp_min(1e-6)
            score_gap=float((((a-b)/scale)**2).mean().sqrt())
            remaining=10-sizes.count(300)
            full=r<=29 and remaining>0 and (score_gap>.85 or remaining>=30-r)
            result=v.new_full((n,),float("inf"));result[idx]=v
            count=60
            if full:
                rest=torch.as_tensor(perm[60:],device=pool.device)
                result[rest]=exact(pool.index_select(1,rest),z)
                count=n
        elif count==n:
            result=exact(pool,z)
        else:
            idx=torch.as_tensor(np.sort(rng.choice(n,count,replace=False)),device=pool.device)
            v=exact(pool.index_select(1,idx),z)
            result=v.new_full((n,),float("inf"));result[idx]=v
        planner.num_elites=k
        sizes.append(count);elite_sizes.append(k);disagreements.append(score_gap)
        return result
    planner.cost_function=score
    # The upstream planner updates its own distribution; capture without modifying source.
    original=planner.unroll
    def unroll(z,*args,**kwargs):
        if "act_suffix" in kwargs:
            m=kwargs["act_suffix"][:,0]
            means.append((best if icem and len(sizes)==30 else current_mean if icem else m).detach().clone())
        return original(z,*args,**kwargs)
    planner.unroll=unroll
    if icem:
        original_plan=planner.plan
        def plan(*args,**kwargs):
            res=original_plan(*args,**kwargs)
            return res._replace(actions=best)
        planner.plan=plan
    def trace():
        return dict(counts=sizes,elites=elite_sizes,disagreement=disagreements,
                    means=torch.stack(means).cpu().numpy())
    return trace
