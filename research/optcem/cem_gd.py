"""Huang et al. (2112.07746), Algorithm 1, adapted to packed JEPA-WMs actions."""
import math

import torch

from evals.simu_env_planning.planning.planning.planner import PlanningResult


def shifted(previous, executed, h):
    ids = torch.arange(h, device=previous.device) + executed
    return previous.index_select(0, ids.clamp_max(len(previous) - 1))


def refine(score, x, limit):
    trials = accepted = 0
    history = []
    for _ in range(10):
        with torch.enable_grad():
            x = x.detach().requires_grad_(True)
            cost = score(x).reshape(())
            grad, = torch.autograd.grad(cost, x)
        x = x.detach()
        if not torch.isfinite(grad).all() or not torch.isfinite(cost):
            raise ValueError("Invalid CEM-GD objective or gradient")
        history.append(cost.detach())
        for trial in range(8):
            trials += 1
            proposal = (x - (0.01 * 0.67**trial) * grad).clamp(-limit, limit)
            if score(proposal).item() < cost.item():
                x = proposal
                accepted += 1
                break
        else:
            break
    history.append(score(x).reshape(()))
    costs = torch.stack(history)
    if not costs.isfinite().all():
        raise ValueError("Nonfinite final cost")
    return x, costs, trials, accepted


@torch.no_grad()
def plan(p, z_init, steps_left=None, *, chunk=300):
    h = min(p.horizon, steps_left or p.horizon)
    prev = p.cemgd_previous
    first = prev is None
    n = 3000 if first else 10
    k = n // 10
    mean = torch.zeros(h, 1, p.action_dim, device=p.device) if first else shifted(prev, p.num_act_stepped, h)
    var = torch.ones_like(mean)
    limit = mean.new_full((p.action_dim,), float("inf"))
    if p.max_norms is not None:
        for dims, bound in zip(p.max_norm_dims, p.max_norms):
            limit[dims] = bound

    def score(a):
        return p.objective(p.unroll(z_init, a), a, keepdims=False).flatten()

    best = None
    for _ in range(5):
        noise = mean.new_empty((h, n, p.action_dim))
        # Inverse CDF of a Gaussian truncated at two standard deviations.
        cut = math.erf(math.sqrt(2))
        noise.uniform_(-cut, cut, generator=p.local_generator).erfinv_().mul_(math.sqrt(2))
        std = torch.minimum(var.sqrt(), (limit - mean.abs()).clamp_min(0) / 2)
        actions = (mean + std * noise).clamp(-limit, limit)
        costs = torch.cat([score(part.contiguous()) for part in actions.split(chunk, dim=1)])
        if costs.shape != (n,) or not costs.isfinite().all():
            raise ValueError("Invalid CEM-GD population scores")
        values, ids = costs.topk(k, largest=False)
        elites = actions.index_select(1, ids)
        if best is None or values[0] < best_cost:
            best, best_cost = elites[:, :1].contiguous(), values[0]
        mean = mean.lerp(elites.mean(1, keepdim=True), 0.9)
        var = var.lerp(elites.var(1, unbiased=False, keepdim=True), 0.9)

    chosen, costs, trials, accepted = refine(score, best, limit)
    p.cemgd_previous = chosen.detach().clone()
    total = 5*n + len(costs) + trials
    p.cemgd_stats = dict(initial_plan=first, cem_candidates=5*n, total_candidates=total,
                         total_pred_steps=h*total, backward_batches=len(costs)-1, accepted=accepted,
                         trials=trials, first_cost=float(costs[0]), final_cost=float(costs[-1]))
    return PlanningResult(actions=chosen[:p.num_act_stepped, 0].contiguous(), losses=costs[:, None])
