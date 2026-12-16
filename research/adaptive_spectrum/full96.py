"""Fixed vs elite-feedback FP32 hybrid, paired on Push-T main96."""
import json
import math
import os
from pathlib import Path
from statistics import mean, median, quantiles
import sys

ROOT = Path(__file__).resolve().parents[2]
MANIFEST = ROOT / "results/2026-12-14/evidence/manifests/pusht_main96.json"


def report(rows):
    print("pairs", len(rows))
    if not rows:
        return
    for key in ("fixed", "elite"):
        a = [r[key] for r in rows]
        times = [r["plan_s"] for r in a]
        print(key, "wins", sum(r["success"] for r in a), "p50", median(times),
              "p95", quantiles(times, n=100, method="inclusive")[94] if len(times)>1 else None,
              "restarts", sum(r["did_restart"] for r in a),
              "first rounds", mean(r["cem_iters"] - 5*r["did_restart"] for r in a),
              "predictions", mean(r["total_pred_steps"] for r in a))
    for lost in (False, True):
        print("lost" if lost else "gained", [r["ep"]["ep_id"] for r in rows
              if r["fixed"]["success"] == lost and r["elite"]["success"] != lost])


def run():
    import torch
    from experiments.paired_eval import build_runtime, prepare_pusht_episode, replay_pusht_action, run_single_act_timed

    folder = Path(os.environ["JEPAWM_LOGS"]).resolve()
    episodes = json.loads(MANIFEST.read_text())
    assert [e["ep_id"] for e in episodes] == list(range(96))
    fixed = json.loads((ROOT / "experiments/configs/spectral300.json").read_text())
    fixed.update(dtype="fp32", fp8_cem=False, restart_fp8_cem=False)
    specs = {"fixed": fixed, "elite": dict(fixed, elite_spectrum=True)}
    torch.set_float32_matmul_precision("highest")
    torch.backends.cudnn.allow_tf32 = False
    assert torch.cuda.device_count() == 1 and torch.cuda.get_device_name().endswith("RTX 3090")
    cfg, data, pre, model, env, agent, sdpa = build_runtime("dino-wm", torch.device("cuda:0"))
    model.float().eval()
    model.model.float()
    assert cfg.action_ratio == 5 and model.action_dim == 10 and cfg.planner.num_elites == 10
    (folder / "specs.json").write_text(json.dumps(specs, indent=2))
    results = []
    with (folder / "pairs.jsonl").open("x") as out:
        for i, ep in enumerate(episodes):
            bundle = prepare_pusht_episode(cfg, data, pre, env, ep)
            if not i:
                for arm, spec in specs.items():
                    warm = dict(spec, cem_iters_min=2, cem_iters_max=2, adam_steps=2, restart_plateau_ratio=0.)
                    action, _, meta = run_single_act_timed(cfg, agent, model, bundle, ep, warm, sdpa)
                    assert action.dtype == torch.float32 and meta["feedback_updates"] == int(arm == "elite")
                    print("warm", arm, action.dtype, meta["feedback_updates"], flush=True)
            row = {"ep": ep}
            for arm in (["fixed", "elite"] if i % 2 == 0 else ["elite", "fixed"]):
                action, t, meta = run_single_act_timed(cfg, agent, model, bundle, ep, specs[arm], sdpa)
                assert action.dtype == torch.float32 and torch.isfinite(action).all()
                updates = meta["cem_iters"] - 1 - int(meta["did_restart"])
                assert meta["feedback_updates"] == (updates if arm == "elite" else 0), meta
                outcome = replay_pusht_action(cfg, pre, env, bundle, action.clone())
                row[arm] = dict(plan_s=t, **meta, **outcome)
                print(i, arm, round(t, 3), outcome["success"], meta["cem_iters"], meta["did_restart"],
                      meta["feedback_updates"], flush=True)
            assert math.isclose(row["fixed"]["iter0_min_cost"], row["elite"]["iter0_min_cost"],
                                rel_tol=1e-5, abs_tol=1e-6)
            print(json.dumps(row, allow_nan=False), file=out, flush=True)
            results.append(row)
    report(results)


if __name__ == "__main__":
    if len(sys.argv) == 2:
        report([json.loads(line) for line in Path(sys.argv[1]).read_text().splitlines(keepends=True)
                if line.endswith("\n")])
    else:
        run()
