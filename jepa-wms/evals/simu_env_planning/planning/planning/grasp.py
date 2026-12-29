"""GRASP GD-sync path adapted from michael-psenka/jepa-wms-grasp.

See research/grasp/README.md for source and differences. Only visual states
are optimized. One-step transitions are independent along the horizon.
"""
import torch
from tensordict import TensorDict

from .planner import Planner, PlanningResult


def visual(z):
    return z["visual"] if isinstance(z, TensorDict) else z


class GRASPPlanner(Planner):
    def __init__(self, model, cfg, generator):
        super().__init__(model.unroll)
        model.requires_grad_(False)
        self.cfg = cfg
        self.generator = generator
        self.action_dim = model.action_dim
        self.num_act_stepped = cfg.num_act_stepped

    def lifted_loss(self, z, states, actions, goal, weight):
        start = visual(z)[:, -1]
        path = torch.cat([start, states, goal], dim=0)
        # Treat time as batch for independent one-step predictions.
        context = path[:-1].detach().unsqueeze(1)
        if isinstance(z, TensorDict):
            proprio = z["proprio"][:, -1:].detach().expand(len(actions), -1, -1, -1)
            context = TensorDict({"visual": context, "proprio": proprio})
        pred = visual(self.unroll(context, actions.unsqueeze(0)))[-1]
        dynamics = (pred - path[1:]).square().flatten(1).mean(1).sum()
        shaping = (pred - goal).square().flatten(1).mean(1).sum()
        return dynamics + weight * shaping

    def sync(self, z, actions, goal):
        actions = actions.detach().clone().requires_grad_()
        opt = torch.optim.Adam([actions], lr=self.cfg.gd_lr)
        for _ in range(self.cfg.gd_opt_steps):
            opt.zero_grad()
            terminal = visual(self.unroll(z, actions.unsqueeze(1)))[-1]
            (terminal - goal).square().mean().backward()
            opt.step()
        return actions.detach().requires_grad_()

    @torch.enable_grad()
    def plan(self, z_init, steps_left=None):
        c = self.cfg
        horizon = c.horizon if steps_left is None else min(c.horizon, steps_left)
        z = z_init.detach()
        assert visual(z).shape[:2] == (1, 1)
        start = visual(z)[:, -1]
        goal = visual(self.objective.target_enc)[:, -1].detach()
        t = torch.linspace(0, 1, horizon + 1, device=start.device)[1:-1]
        states = (start + t.view(-1, 1, 1, 1, 1) * (goal - start)).requires_grad_()
        actions = start.new_zeros(horizon, self.action_dim, requires_grad=True)
        losses = []
        for step in range(c.opt_steps):
            phase = step % c.gd_interval
            if phase == 0:
                opt = torch.optim.Adam([{"params": [actions], "lr": c.lr_a},
                                        {"params": [states], "lr": c.lr_s}])
            fraction = phase / max(c.gd_interval - 1, 1)
            noise = c.init_noise_scale + fraction * (c.min_noise_scale - c.init_noise_scale)
            weight = c.init_goal_weight + fraction * (c.min_goal_weight - c.init_goal_weight)
            opt.zero_grad()
            loss = self.lifted_loss(z, states, actions, goal, weight)
            loss.backward()
            opt.step()
            losses.append(loss.detach())
            with torch.no_grad():
                if horizon > 1 and noise > 0:
                    states.add_(torch.randn(states.shape, device=start.device, generator=self.generator), alpha=noise)
            if phase == c.gd_interval - 1:
                actions = self.sync(z, actions, goal)
        with torch.no_grad():
            traj = self.unroll(z, actions.unsqueeze(1))
            history = torch.stack(losses).cpu().unsqueeze(1)
            if not torch.isfinite(history).all() or not torch.isfinite(actions).all():
                raise FloatingPointError("Nonfinite GRASP trajectory")
            return PlanningResult(actions=actions.detach()[:self.num_act_stepped], losses=history,
                                  prev_elite_losses_mean=history, prev_elite_losses_std=torch.zeros_like(history),
                                  predicted_best_encs_over_iterations=[traj])
