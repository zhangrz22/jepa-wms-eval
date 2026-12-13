"""Rescore only ambiguous rank components, preserving order between components."""
import numpy as np
import torch



def components(sorted_scores, multiplier):
    scores = sorted_scores
    radius = multiplier * max(scores[29]-scores[0],1e-8)
    edges = np.diff(scores)<=2*radius
    end = 10
    while end<len(scores) and scores[end]-scores[9]<=2*radius:
        end+=1
    groups=[]
    start=0
    for j in range(end):
        if j==end-1 or not edges[j]:
            if j>start:
                groups.append((start,j+1))
            start=j+1
    return groups


def configure(agent,method,task,limit,multiplier,donor_widths=None):
    if __package__:
        from research.cem_interventions.policies import install
    else:
        from policies import install
    planner=agent.planner
    exact=planner.cost_function
    elite_orders=[]
    widths=[]
    step_counts=[]
    cached = None
    def score(pool,z):
        nonlocal cached
        n=pool.shape[1]
        if method=="fixed16":
            values=exact(pool,z)
            order=values.argsort()
            width=n
            steps=6*n
        else:
            with torch.autocast("cuda",dtype=torch.float16):
                pred=planner.unroll(z,pool)
            values=planner.objective(pred.apply(lambda x:x.float()),pool)
            approx=values.argsort()
            if method == "reuse12":
                if cached is None:
                    idx = approx[:14]
                else:
                    idx = approx[(approx < 1) | (approx > 3)][:12]
                checked = exact(pool[:, idx].contiguous(), z)
                values = values.new_full((n,), float("inf"))
                values[idx] = checked
                if cached is not None:
                    values[1:4] = cached
                order = values.argsort()
                cached = values[order[:3]].clone()
                width = len(idx)
            elif method in ("gap","relative"):
                groups=components(values[approx].detach().cpu().numpy(),multiplier)
                order=approx.clone()
                width=sum(b-a for a,b in groups)
                if groups:
                    indices=torch.cat([approx[a:b] for a,b in groups])
                    scores=exact(pool[:,indices].contiguous(),z)
                    pos=0
                    for a,b in groups:
                        sub=scores[pos:pos+b-a].argsort()
                        order[a:b]=approx[a:b][sub]
                        pos+=b-a
                # iCEM consumes only the ordering of returned values.
                values=torch.empty_like(values)
                values[order]=torch.arange(n,device=pool.device,dtype=values.dtype)
            elif method=="borrowed":
                width=donor_widths[task][len(widths)]
                order=approx.clone()
                idx=approx[:width]
                checked=exact(pool[:,idx].contiguous(),z)
                order[:width]=idx[checked.argsort()]
                values=torch.empty_like(values)
                values[order]=torch.arange(n,device=pool.device,dtype=values.dtype)
            else:
                width={"top14":14,"rerank":20,"top12":12,"top10":10}[method]
                idx=approx[:width]
                checked=exact(pool[:,idx].contiguous(),z)
                values=values.new_full((n,),float("inf"))
                values[idx]=checked
                order=values.argsort()
            steps=6*(n+width)
        widths.append(width)
        elite_orders.append(order[:10].detach().clone())
        step_counts.append(steps)
        return values

    planner.cost_function=score
    install(planner,"icem",115000+task)
    planner.iterations=limit
    def audit():
        assert len(widths)==limit
        return dict(widths=widths,orders=torch.stack(elite_orders).cpu().tolist())
    return agent.act,lambda:(len(widths),sum(step_counts)),audit
