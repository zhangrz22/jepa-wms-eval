"""GradCEM adaptation of homangab/gradcem 02a8b36, mpc/gradcem.py."""
import torch
from evals.simu_env_planning.planning.planning.planner import PlanningResult


def evaluate(p, z, actions, chunk):
    costs, grads = [], []
    for part in actions.split(chunk, 1):
        with torch.enable_grad():
            x = part.detach().contiguous().requires_grad_(True)
            cost = p.objective(p.unroll(z, x), x, keepdims=False).flatten()
            grad, = torch.autograd.grad(cost.sum(), x)
        costs.append(cost.detach())
        grads.append(grad)
    return torch.cat(costs), torch.cat(grads, dim=1)


@torch.no_grad()
def plan(p, z_init, steps_left=None, *, chunk=10, lr=0.1):
    h = min(p.horizon, steps_left or p.horizon)
    n, k = p.num_samples, p.num_elites

    def noise(count):
        return torch.randn(h, count, p.action_dim, device=p.device, generator=p.local_generator)

    actions = noise(n).requires_grad_()
    optimizer = torch.optim.RMSprop([actions], lr=lr)
    trace = []
    for _ in range(p.iterations):
        # The release ranks by pre-step returns, then fits the updated elites.
        costs, grad = evaluate(p, z_init, actions, chunk)
        norm = grad.norm(dim=-1, keepdim=True) + 1e-6
        actions.grad = (grad / norm) * norm.clamp(max=1.)
        optimizer.step()
        ids = costs.topk(k, largest=False, sorted=False).indices
        elite = actions.index_select(1, ids)
        mean = elite.mean(1, keepdim=True)
        std = elite.std(1, unbiased=False, keepdim=True)
        # Preserve per-slot optimizer state across resampling as in the release.
        replace = costs.topk(n-k, largest=True, sorted=False).indices
        actions[:, replace] = mean + std * noise(n-k)
        trace.append(torch.stack((costs.min(), grad.norm())))
    trace = torch.stack(trace)
    if not trace.isfinite().all() or not actions.isfinite().all():
        raise ValueError("Nonfinite GradCEM search")
    p.grad_trace = trace
    best = costs.topk(1, largest=False).indices
    chosen = actions.index_select(1, best)[:, 0]
    return PlanningResult(actions=chosen[:p.num_act_stepped].contiguous(), losses=trace[:, :1])
