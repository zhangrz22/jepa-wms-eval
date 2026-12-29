"""Paired five-round FP32 Push-T pilot. Timing includes encoding, excludes replay."""
import json
import os
from pathlib import Path
from time import perf_counter

import torch

from experiments.paired_eval import (
    _get_fast_unroll_for_model, build_runtime, prepare_obs, prepare_pusht_episode, replay_pusht_action,
)
from research.adaptive_spectrum.elite import update
from research.adaptive_spectrum.spectrum import prior, sample

ROOT = Path(__file__).resolve().parents[2]


def search(score, raw_gen, device, adaptive):
    power = prior(30, device)
    mean = torch.zeros(6, 1, 10, device=device)
    std = torch.ones_like(mean)
    trace = []
    for r in range(5):
        raw = torch.randn(6, 300, 10, generator=raw_gen, device=device)
        a = (mean + std * sample(raw, power)).contiguous()
        a[:, 0] = mean[:, 0]
        scores = score(a).flatten()
        assert scores.shape == (300,)
        costs, ids = scores.topk(10, largest=False)
        best = a.index_select(1, ids)
        mean = best.mean(1, keepdim=True)
        std = best.std(1, keepdim=True)
        trace.append(torch.stack([costs[0], costs.mean(), power[0]/30]))
        if adaptive and r < 4:
            power = update(raw, scores, power, 10)
    return mean[:, 0].contiguous(), best[:, 0].contiguous(), torch.stack(trace)


@torch.no_grad()
def run():
    output = Path(os.environ["JEPAWM_LOGS"]) / "paired.jsonl"
    episodes = json.loads((ROOT / "results/2026-12-14/evidence/manifests/pusht_dev21.json").read_text())
    assert len(episodes) == 21
    torch.set_float32_matmul_precision("highest")
    torch.backends.cudnn.allow_tf32 = False
    assert torch.cuda.device_count() == 1
    device = torch.device("cuda:0")
    cfg, data, pre, model, env, agent, _ = build_runtime("dino-wm", device)
    model.float().eval()
    p = agent.planner
    assert (p.horizon, p.num_samples, p.num_elites, p.action_dim) == (6, 300, 10, 10)
    assert p.max_norms is None and p.var_scale == 1 and not p.momentum_std and not p.momentum_mean
    fast = _get_fast_unroll_for_model(model, dict(dtype="fp32", compile_mode="default"))
    gen = agent.local_gpu_generator
    with output.open("x") as out:
        for i, ep in enumerate(episodes):
            bundle = prepare_pusht_episode(cfg, data, pre, env, ep)
            obs = prepare_obs(cfg.task_specification.obs, bundle["init_obs"])
            agent.set_goal(prepare_obs(cfg.task_specification.obs, bundle["goal_obs"]))
            assert not agent.objective.sum_all_diffs

            def score(a):
                pred = fast.unroll(z, act_suffix=a, return_final_only=True)
                return agent.objective(pred, a).flatten()

            if i == 0:
                z = model.encode(obs.to(device).unsqueeze(0), act=True)
                gen.manual_seed(ep["plan_seed"])
                raw = torch.randn(6, 300, 10, device=device, generator=gen)
                a = sample(raw, prior(30, device)).contiguous()
                a[:, 0] = 0
                ref = agent.objective(p.unroll(z, a), a).flatten()
                costs = score(a)
                overlap = len(set(ref.topk(10, largest=False).indices.tolist()) &
                              set(costs.topk(10, largest=False).indices.tolist()))
                print("warm", overlap, float((ref-costs).abs().max()), flush=True)
                assert overlap >= 9 and torch.allclose(ref, costs, rtol=1e-3, atol=1e-5)
                update(raw, costs, prior(30, device), 10)
                del a, ref, costs, raw, z
            result = {}
            for arm in (["fixed", "elite"] if i % 2 == 0 else ["elite", "fixed"]):
                gen.manual_seed(ep["plan_seed"])
                torch.cuda.synchronize()
                torch.cuda.reset_peak_memory_stats()
                start = perf_counter()
                z = model.encode(obs.to(device).unsqueeze(0), act=True)
                mean, best, trace = search(score, gen, device, arm == "elite")
                torch.cuda.synchronize()
                elapsed = perf_counter() - start
                assert trace.isfinite().all() and mean.dtype == torch.float32
                result[arm] = dict(plan_s=elapsed, peak=torch.cuda.max_memory_allocated(), trace=trace.tolist())
                for key, act in (("mean", mean), ("best", best)):
                    result[arm][key] = replay_pusht_action(cfg, pre, env, bundle, act.clone())
                print(i, arm, elapsed, result[arm]["mean"]["success"], result[arm]["best"]["success"], flush=True)
            torch.testing.assert_close(torch.tensor(result["fixed"]["trace"][0]), torch.tensor(result["elite"]["trace"][0]))
            print(json.dumps(dict(ep=ep, **result), allow_nan=False), file=out, flush=True)


if __name__ == "__main__":
    run()
