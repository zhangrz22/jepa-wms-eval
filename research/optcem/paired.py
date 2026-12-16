"""Full-budget paired FP32 CEM development benchmark."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import sys
import time

import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from experiments.paired_eval import (
    _get_fast_unroll_for_model, build_runtime, prepare_obs, prepare_pusht_episode, replay_pusht_action,
)


@torch.no_grad()
def run():
    parser = argparse.ArgumentParser()
    parser.add_argument("model", choices=["dino-wm", "jepa-wm"])
    parser.add_argument("--episodes", type=int, default=4, choices=range(1, 22))
    args = parser.parse_args()
    output = Path(os.environ["JEPAWM_LOGS"]) / (args.model + ".jsonl")
    manifest = ROOT / "results/2026-12-14/evidence/manifests/pusht_dev21.json"
    episodes = json.loads(manifest.read_text())[:args.episodes]
    torch.set_float32_matmul_precision("highest")
    torch.backends.cudnn.allow_tf32 = False
    cfg, data, pre, model, env, agent, sdpa = build_runtime(args.model, torch.device("cuda:0"))
    model.float().eval()
    p = agent.planner
    assert (p.horizon, p.num_samples, p.iterations, p.num_elites) == (6, 300, 30, 10)
    assert not p.distribute_planner and not p.decode_each_iteration
    original = p.unroll
    fast = _get_fast_unroll_for_model(model, dict(dtype="fp32", compile_mode="default"))

    def optimized(z, actions):
        return fast.unroll(z, act_suffix=actions, return_final_only=True)

    def record(**row):
        line = json.dumps(row, allow_nan=False)
        with output.open("a") as f:
            print(line, file=f)
        print(line, flush=True)

    record(model=args.model, gpu=torch.cuda.get_device_name(), torch_version=torch.__version__,
           default_sdpa=sdpa, matmul=torch.get_float32_matmul_precision(),
           manifest_sha256=hashlib.sha256(manifest.read_bytes()).hexdigest(), budget=[300, 30, 10, 6])
    for i, ep in enumerate(episodes):
        bundle = prepare_pusht_episode(cfg, data, pre, env, ep)
        obs = prepare_obs(cfg.task_specification.obs, bundle["init_obs"])
        agent.set_goal(prepare_obs(cfg.task_specification.obs, bundle["goal_obs"]))
        assert not agent.objective.sum_all_diffs
        # Both paths see the same initial candidate bank, outside timing.
        z = model.encode(obs.to(agent.device).unsqueeze(0), act=True)
        gen = agent.local_gpu_generator
        gen.manual_seed(ep["plan_seed"])
        a = p.var_scale * torch.randn(6, 300, p.action_dim, device=p.device, generator=gen)
        a[:, 0] = 0
        if p.max_norms is not None:
            for dims, limit in zip(p.max_norm_dims, p.max_norms):
                a[:, :, dims] = a[:, :, dims].clamp(-limit, limit)
        ref = original(z, a)
        costs = agent.objective(ref, a).flatten()
        last = {k: ref[k][-1].clone() for k in ("visual", "proprio")}
        del ref
        pred = optimized(z, a)
        scores = agent.objective(pred, a).flatten()
        errors = {k: float((pred[k][-1]-v).norm()/v.norm().clamp_min(1e-12)) for k, v in last.items()}
        overlap = len(set(costs.topk(10, largest=False).indices.tolist()) &
                      set(scores.topk(10, largest=False).indices.tolist()))
        err = float((scores-costs).abs().max())
        record(check=i, rel_l2=errors, max_cost_error=err, top10=overlap)
        if max(errors.values()) > 1e-3 or overlap < 9 or not torch.allclose(costs, scores, rtol=1e-3, atol=1e-5):
            raise RuntimeError("First-round numerical check failed")
        del pred, last, a, z, costs, scores
        results, actions = {}, {}
        for name in (["original", "optimized"] if i % 2 == 0 else ["optimized", "original"]):
            p.omit_diagnostics = name == "optimized"
            p.unroll = optimized if p.omit_diagnostics else original
            p._prev_mean = None
            agent._predicted_best_encs_over_iterations = None
            gen.manual_seed(ep["plan_seed"])
            torch.cuda.synchronize()
            torch.cuda.reset_peak_memory_stats()
            start = time.perf_counter()
            act = agent.act(obs, steps_left=6)
            torch.cuda.synchronize()
            elapsed = time.perf_counter() - start
            peak = torch.cuda.max_memory_allocated()
            assert torch.isfinite(act).all() and act.dtype == torch.float32
            actions[name] = act.clone()
            replay = replay_pusht_action(cfg, pre, env, bundle, act.clone())
            results[name] = dict(seconds=elapsed, peak_bytes=peak, **replay)
            print(i, name, results[name], flush=True)
        delta = actions["original"] - actions["optimized"]
        record(episode=i, task=ep, action_max=float(delta.abs().max()), action_rmse=float(delta.square().mean().sqrt()),
               speedup=results["original"]["seconds"]/results["optimized"]["seconds"], **results)


if __name__ == "__main__":
    run()
