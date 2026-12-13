"""One real dev episode. Change the execution batch, never the CEM population."""
import argparse
import json
import os
import statistics
import time
from pathlib import Path

import torch

import paired_eval as ev


@torch.no_grad()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", default="dino-wm", choices=["dino-wm", "jepa-wm"])
    parser.add_argument("--batches", nargs="+", type=int, default=[300, 30, 20, 12, 50])
    args = parser.parse_args()
    ep = json.loads((Path(os.environ["JEPAWM_LOGS"]) / "manifests/pusht_dev21.json").read_text())[0]
    cfg, dset, prep, model, env, agent, sdpa = ev.build_runtime(args.model, torch.device("cuda:0"))
    bundle = ev.prepare_pusht_episode(cfg, dset, prep, env, ep)
    planner = ev.install_planner(cfg, agent, model, ev.parse_spec("fp16_v31_K8_S10_restart"), sdpa)
    agent.set_goal(ev.prepare_obs(cfg.task_specification.obs, bundle["goal_obs"]))
    obs = ev.prepare_obs(cfg.task_specification.obs, bundle["init_obs"]).to("cuda").unsqueeze(0)
    rng = agent.local_gpu_generator.manual_seed(ep["plan_seed"])
    n = planner.num_samples
    actions = planner.var_scale * torch.randn(planner.horizon, n, planner.action_dim, generator=rng, device="cuda")
    actions[:, 0] = 0
    planner._clip_max_norms_(actions)
    print(torch.__version__, torch.cuda.get_device_name(), ep)
    with ev.autocast_ctx("fp16"):
        z = model.encode(obs, act=True)
        for size in dict.fromkeys([n, *args.batches]):
            assert n % size == 0
            planner.exp_cfg["eval_chunk_size"] = size
            # Warm the shape before recording any timing.
            planner._eval_costs(z, actions[:, :size], False)
            torch.cuda.synchronize()
            torch.cuda.reset_peak_memory_stats()
            timings = []
            for _ in range(4):
                t = time.perf_counter()
                costs = planner._eval_costs(z, actions, False)
                torch.cuda.synchronize()
                timings.append(1000 * (time.perf_counter() - t))
            if size == n:
                ref = costs.clone()
            k = planner.num_elites
            overlap = len(set(ref.topk(k, largest=False).indices.tolist()) &
                          set(costs.topk(k, largest=False).indices.tolist()))
            print(json.dumps(dict(batch=size, n=n, median_ms=statistics.median(timings), times_ms=timings,
                                  max_abs=(ref - costs).abs().max().item(), equal=int((ref == costs).sum()),
                                  overlap=overlap, k=k, peak_gb=torch.cuda.max_memory_allocated() / 1e9)), flush=True)


if __name__ == "__main__":
    main()
