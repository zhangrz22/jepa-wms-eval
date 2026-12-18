"""Independent COSTGRAD selector for the released single-view CEM checkpoints."""
import json
from contextlib import contextmanager, ExitStack
from pathlib import Path
from time import perf_counter

import torch
from tensordict import TensorDict


def record(agent, **values):
    path = Path(agent.cfg.work_dir) / f"planning-{agent.cfg.rank}.jsonl"
    with path.open("a") as stream:
        print(json.dumps(values, allow_nan=False), file=stream)


def visual(z):
    return z if torch.is_tensor(z) else z["visual"]


def subset(z, ids):
    x = visual(z).flatten(3, 4).index_select(3, ids).unsqueeze(4)
    if torch.is_tensor(z):
        return x
    p = z["proprio"]
    return TensorDict({"visual": x, "proprio": p.index_select(2, ids) if p.size(2) == 256 else p})


@torch.enable_grad()
def probe(model, z, target, k, anchors=0., generator=None):
    """Algorithm 1 and Appendix B. Use normalized zeros before the learned encoders."""
    x = visual(z)[:, -1:].detach().requires_grad_()
    wm = model.model
    action = wm.encode_act(x.new_zeros(1, 1, model.action_dim))
    proprio = None
    if isinstance(z, TensorDict):
        proprio = wm.encode_proprio(x.new_zeros(1, 1, wm.proprio_dim))
    prediction, _, _ = wm.forward_pred(x, action, proprio)
    loss = (prediction - visual(target)[:, -1:]).float().square().sum()
    grad, = torch.autograd.grad(loss, x)
    scores = grad.float().flatten(3, 4).square().sum((0, 1, 2, 4))
    if not torch.isfinite(scores).all() or scores.max() == 0:
        raise ValueError("Invalid COSTGRAD probe")
    return select(scores, k, anchors, generator)


def select(scores, k, anchors, generator):
    n = min(k - 1, round(k * anchors))
    if not n:
        return scores.topk(k).indices.sort().values
    order = scores.argsort(descending=True)
    top, rest = order[:k - n], order[k - n:]
    sample = torch.randperm(len(rest), generator=generator)[:n].to(order.device)
    return torch.cat((top, rest[sample])).sort().values


@contextmanager
def compressed(wm, ids, window):
    """Cache original spatial positions and frame-causal mask for one CEM call."""
    pred = wm.predictor
    frames = torch.arange(window, device=ids.device)
    positions = (frames[:, None] * 256 + ids).flatten()
    times = frames.repeat_interleave(ids.numel())
    causal = times[:, None] >= times[None, :]
    with ExitStack() as stack:
        def install(module, name, value):
            assert not hasattr(module, name)
            setattr(module, name, value)
            stack.callback(delattr, module, name)

        install(pred, "active_count", ids.numel())
        if wm.pred_type == "AdaLN":
            assert pred.cond_tokens == 0
            install(pred, "active_positions", positions[None])
            install(pred, "active_mask", causal)
        elif wm.pred_type == "dino_wm":
            install(pred, "active_embedding", pred.pos_embedding.index_select(1, positions))
            for attn, _ in pred.transformer.layers:
                install(attn, "active_mask", causal)
        else:
            raise ValueError(wm.pred_type)
        yield


@torch.no_grad()
def timed_plan(agent, obs, steps_left, raw_obs):
    cfg = agent.cfg.token_eval
    model = agent.model
    if not hasattr(agent, "selection_rng"):
        model.requires_grad_(False)
        agent.selection_rng = torch.Generator(device="cpu").manual_seed(agent.cfg.local_seed)
        if cfg.method == "costgrad":
            # Outside the timer, verify all-token parity on this checkpoint.
            initial = model.encode(obs, act=True)
            ids = torch.arange(256, device=visual(initial).device)
            actions = torch.zeros(agent.planner.horizon, 2, agent.planner.action_dim, device=ids.device)
            dense = model.unroll(initial, actions)
            with compressed(model.model, ids, model.ctxt_window):
                sparse = model.unroll(subset(initial, ids), actions)
            for key in (["visual", "proprio"] if isinstance(dense, TensorDict) else [None]):
                a, b = (dense[key], sparse[key]) if key else (dense, sparse)
                torch.testing.assert_close(a, b.reshape_as(a), rtol=1e-4, atol=1e-5)
            if cfg.get("diagnose"):
                diagnose(agent, initial)
            del dense, sparse, a, b, initial
            print("COSTGRAD all-token rollout parity passed", flush=True)
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    start = perf_counter()
    z = model.encode(obs, act=True)
    assert visual(z).shape[2:5] == (1, 16, 16)
    target = agent.objective.target_enc
    with ExitStack() as stack:
        if cfg.method != "full":
            if cfg.method == "costgrad":
                ids = probe(model, z, target, cfg.k, cfg.get("anchors", 0.), agent.selection_rng)
            else:
                ids = torch.randperm(256, generator=agent.selection_rng)[:cfg.k].sort().values.to(visual(z).device)
            z = subset(z, ids)
            agent.objective.target_enc = subset(target, ids)
            stack.callback(setattr, agent.objective, "target_enc", target)
            stack.enter_context(compressed(model.model, ids, model.ctxt_window))
        actions = agent.plan(z, steps_left=steps_left).cpu()
    feedback = {}
    if cfg.get("hand_guidance"):
        actions, distance, gain = damp_reach_actions(
            actions, raw_obs["proprio"], agent.hand_target, agent.initial_distance,
            agent.preprocessor, goal_feedback=True
        )
        if agent.initial_distance is None:
            agent.initial_distance = distance
        feedback = dict(guide=True, distance=distance, gain=gain)
    torch.cuda.synchronize()
    record(agent, **feedback, plan_s=perf_counter() - start, peak_bytes=torch.cuda.max_memory_allocated(),
           method=cfg.method, tokens=cfg.k, anchors=cfg.get("anchors", 0.))
    return actions


@torch.no_grad()
def diagnose(agent, z, episode=None):
    """Compare identical action pools. Never advance the planner or selector RNG."""
    model, planner = agent.model, agent.planner
    wm = model.model
    pred = wm.predictor
    device = visual(z).device
    rng = torch.Generator(device=device).manual_seed(123 + (episode or 0))
    actions = torch.randn(planner.horizon, 64, model.action_dim, device=device, generator=rng) * planner.var_scale
    actions[:, 0] = 0
    target = agent.objective.target_enc
    dense = model.unroll(z, actions)
    full_cost = agent.objective(dense, actions)
    settings = [(128, 0.), (128, .8), (160, 0.), (192, 0.), (224, 0.), (240, 0.)]
    if episode is not None:
        settings = [(128, 0.), (240, 0.)]
    for k, anchors in settings:
        ids = probe(model, z, target, k, anchors, torch.Generator().manual_seed(agent.cfg.local_seed))
        with compressed(wm, ids, model.ctxt_window):
            approx = model.unroll(subset(z, ids), actions)
        with ExitStack() as stack:
            stack.callback(setattr, agent.objective, "target_enc", target)
            agent.objective.target_enc = subset(target, ids)
            cost = agent.objective(approx, actions)
            oracle = agent.objective(subset(dense, ids), actions)
        # Independent dense reference: remove only the discarded keys from attention.
        frames = torch.arange(model.ctxt_window, device=device).repeat_interleave(256)
        keep = torch.zeros(256, dtype=torch.bool, device=device)
        keep[ids] = True
        mask = (frames[:, None] >= frames[None, :]) & keep.repeat(model.ctxt_window)[None, :]
        with ExitStack() as stack:
            if wm.pred_type == "AdaLN":
                stack.callback(setattr, pred, "attn_mask", pred.attn_mask)
                pred.attn_mask = mask
            else:
                for attn, _ in pred.transformer.layers:
                    attn.active_mask = mask
                    stack.callback(delattr, attn, "active_mask")
            reference = subset(model.unroll(z, actions[:, :4]), ids)
        errors = {}
        for key in ("visual", "proprio"):
            expected = reference[key]
            errors[key] = float((approx[key][:, :4] - expected).norm() / expected.norm().clamp_min(1e-8))

        def rho(values):
            ranks = torch.stack([v.argsort().argsort() for v in (full_cost, values)])
            return float(torch.corrcoef(ranks.float())[0, 1])

        overlap = torch.isin(cost.argsort()[:10], full_cost.argsort()[:10]).sum().item()
        metrics = dict(k=k, anchors=anchors, masked_error=errors, rho=rho(cost),
                       oracle_rho=rho(oracle), overlap=overlap)
        if episode is None:
            print("DIAG", json.dumps(metrics), flush=True)
        else:
            with (Path(agent.cfg.work_dir) / "rank_audit.jsonl").open("a") as stream:
                print(json.dumps(dict(episode=episode, **metrics), allow_nan=False), file=stream)


def damp_reach_actions(action, proprio, goal, initial_distance, preprocessor, *, goal_feedback=False):
    """Blend planned XYZ commands with zero or a proportional correction near a hand goal."""
    error = goal[-1, :3] - proprio[-1, :3]
    distance = float(error.norm())
    if initial_distance is None:
        initial_distance = distance
    gain = min(1., 2 * distance / initial_distance) if initial_distance else float(distance > 0)
    if gain < 1:
        physical = preprocessor.denormalize_actions(action.reshape(-1, 4))
        physical[:, :3] = physical[:, :3].clamp(-1, 1) * gain
        if goal_feedback and initial_distance:
            # The correction norm equals gain inside the damping region.
            # No simulator state, success threshold or action scale is required.
            physical[:, :3] += (1 - gain) * (2 * error / initial_distance)
        out = preprocessor.normalize_actions(physical)
        out[:, 3] = action.reshape(-1, 4)[:, 3]
        action = out.reshape_as(action)
    return action, distance, gain
