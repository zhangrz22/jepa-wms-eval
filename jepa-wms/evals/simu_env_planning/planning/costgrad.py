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
def probe(model, z, target, k):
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
    return scores.topk(k).indices.sort().values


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
def timed_plan(agent, obs, steps_left):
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
                ids = probe(model, z, target, cfg.k)
            else:
                ids = torch.randperm(256, generator=agent.selection_rng)[:cfg.k].sort().values.to(visual(z).device)
            z = subset(z, ids)
            agent.objective.target_enc = subset(target, ids)
            stack.callback(setattr, agent.objective, "target_enc", target)
            stack.enter_context(compressed(model.model, ids, model.ctxt_window))
        actions = agent.plan(z, steps_left=steps_left).cpu()
    torch.cuda.synchronize()
    record(agent, plan_s=perf_counter() - start, peak_bytes=torch.cuda.max_memory_allocated(),
           method=cfg.method, tokens=cfg.k)
    return actions
