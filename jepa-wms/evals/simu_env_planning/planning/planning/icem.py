"""iCEM adapted to JEPA-WMs action packing and multi-step execution."""
import torch

from .planner import CEMPlanner, PlanningResult


def population_sizes(initial, iterations, elites, decay):
    sizes = []
    for _ in range(iterations):
        sizes.append(initial)
        initial = max(2 * elites, int(initial / decay))
    return sizes


class ICEMPlanner(CEMPlanner):
    def __init__(self, *, frame_pack, noise_beta, factor_decrease_num, fraction_elites_reused,
                 alpha, bounds=None, eval_chunk_size=None, **kwargs):
        super().__init__(**kwargs)
        if self.distribute_planner or self.action_dim % frame_pack or self.decode_each_iteration:
            raise ValueError("iCEM requires local scoring, packed actions and decoding disabled")
        self.pack = frame_pack
        self.beta = noise_beta
        self.reuse = int(fraction_elites_reused * self.num_elites)
        self.alpha = alpha
        self.bounds = bounds
        self.eval_chunk_size = eval_chunk_size
        self.sizes = population_sizes(self.num_samples, self.iterations, self.num_elites, factor_decrease_num)
        self.reset()

    def reset(self):
        self.tail = self.shifted = None
        self.last_plan_meta = {}

    reset_episode_state = reset

    def _sample(self, mean, std, count, weights):
        # One spectrum per physical action dimension, including within each packed step.
        h, d = mean.shape
        n = h * self.pack
        white = torch.randn(count, d // self.pack, n, device=self.device, generator=self.local_generator)
        noise = torch.fft.irfft(torch.fft.rfft(white) * weights, n=n)
        noise = noise.transpose(1, 2).reshape(count, h, d).transpose(0, 1)
        actions = mean[:, None] + std[:, None] * noise
        if self.bounds is not None:
            actions = actions.clamp(*self.bounds)
        return actions

    @torch.no_grad()
    def plan(self, z_init, steps_left=None):
        h = self.horizon if steps_left is None else min(steps_left, self.horizon)
        mean = torch.zeros(h, self.action_dim, device=self.device)
        if self.tail is not None and len(self.tail):
            n = min(h, len(self.tail))
            mean[:n] = self.tail[:n]
            mean[n:] = self.tail[-1]
        std = torch.full_like(mean, self.var_scale)
        n = h * self.pack
        freq = torch.fft.rfftfreq(n, device=self.device).clamp_min(1 / n)
        weights = freq.pow(-self.beta / 2)
        # Unit marginal variance, including the real DC and (if present) Nyquist coefficients.
        energy = 2 * weights.square().sum() - weights[0].square()
        if n % 2 == 0:
            energy -= weights[-1].square()
        weights *= (n / energy).sqrt()
        history = []
        self.counts = []
        for i, count in enumerate(self.sizes):
            pool = self._sample(mean, std, count, weights)
            if i == len(self.sizes) - 1:
                pool[:, 0] = mean
            if i == 0 and self.shifted is not None and self.reuse:
                # New observation invalidates all old scores.
                extra = self._sample(mean, std, self.reuse, weights)
                prefix = min(h, len(self.shifted))
                extra[:prefix] = self.shifted[:prefix]
                pool = torch.cat((pool, extra), dim=1)
            if self.eval_chunk_size and pool.size(1) > self.eval_chunk_size:
                scores = torch.cat([self.cost_function(part.contiguous(), z_init).reshape(-1)
                                    for part in pool.split(self.eval_chunk_size, dim=1)])
            else:
                scores = self.cost_function(pool.contiguous(), z_init).reshape(-1)
            self.counts.append(pool.size(1))
            if i and self.reuse:
                pool = torch.cat((pool, elites[:, :self.reuse]), dim=1)
                scores = torch.cat((scores, costs[:self.reuse]))
            costs, indices = scores.topk(self.num_elites, largest=False, sorted=True)
            elites = pool.index_select(1, indices)
            mean.lerp_(elites.mean(1), 1 - self.alpha)
            std.lerp_(elites.std(1, unbiased=False), 1 - self.alpha)
            history.append(torch.stack((costs[0], costs.mean(), costs.std(unbiased=False))))
        trace = torch.stack(history).cpu()
        if not torch.isfinite(trace).all() or not torch.isfinite(elites).all():
            raise FloatingPointError("Non-finite iCEM score or action")
        step = min(h, self.num_act_stepped)
        self.tail = mean[step:].clone()
        self.shifted = elites[step:, :self.reuse].clone() if step < h else None
        self.last_plan_meta = dict(
            iters_run=len(self.counts), cem_iters=len(self.counts), stop_reason="native_icem",
            total_candidates=sum(self.counts), total_pred_steps=sum(self.counts) * h,
            final_elite_mean=float(trace[-1, 1]), icem_counts=self.counts,
            cached_candidates=self.reuse * (len(self.counts) - 1),
        )
        return PlanningResult(actions=elites[:step, 0].contiguous(), losses=trace[:, :1],
                              prev_elite_losses_mean=trace[:, 1:2], prev_elite_losses_std=trace[:, 2:],
                              predicted_best_encs_over_iterations=[])
