"""Push-T counterfactuals from one search, one Adam trajectory and one fresh retry."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
import os
from pathlib import Path
import random
import subprocess
import sys
import time

from branch_study import ROOT, idle_card, probe, save
from main_method import PUSHT_METHOD

A = "val96_seed1_r8"
SPLITS = ("train185", A, "fresh84")


def digest(raw):
    return hashlib.sha256(raw).hexdigest()


def fresh_windows(folder, split="fresh84"):
    """Sample unused offsets per validation trajectory, never chosen using scores."""
    assert split in ("fresh84", "cut42")
    followup = split == "cut42"
    lengths, used = {}, set()
    prior = ("dev21", A, "main96") + (("fresh84",) if followup else ())
    for label in prior:
        for ep in json.loads((folder / f"pusht_{label}.json").read_text()):
            i = ep["traj_id"]
            lengths[i] = ep["seq_length"]
            used.add((i, ep["offset"]))
    assert len(lengths) == 21
    rng, rows = random.Random(20261216 if followup else 20261215), []
    seed = 3800000 if followup else 3600000
    for i, size in sorted(lengths.items()):
        unused = [j for j in range(size - 30) if (i, j) not in used]
        for offset in rng.sample(unused, 2 if followup else 4):
            k = len(rows)
            rows.append(dict(ep_id=k, traj_id=i, offset=offset, seq_length=size, traj_len=31,
                             split=split, ep_seed=seed + k, plan_seed=seed + 100000 + k))
    return rows


def replay_trace(planner, trace, meta, elapsed, action, replay):
    """Evaluate every prefix after the measured call. Adam never draws random numbers."""
    import torch
    from experiments.hybrid_planner import _to_fp32_enc

    spec = planner.exp_cfg
    steps = trace["steps"]
    assert meta["did_restart"] and len(steps) == spec["adam_steps"] + 1 == 11
    assert meta["adam_steps_run"] == 20
    assert meta["total_candidates"] == spec["cem_samples"] * meta["cem_iters"] + 192
    assert meta["total_pred_steps"] == 6 * meta["total_candidates"]
    retry_s = trace["retry_end"] - trace["retry_start"]
    assert 0 < retry_s < elapsed
    outcomes, cuts = {}, []

    def store_action(a):
        cpu = a.detach().float().cpu().contiguous()
        assert torch.isfinite(cpu).all()
        key = digest(cpu.numpy().tobytes())
        if key not in outcomes:
            outcomes[key] = replay(cpu)
        return key

    retry_id = store_action(trace["retry"])
    end = steps[-1][0]
    with torch.no_grad(), planner._autocast_ctx():
        for stamp, best, a, center, b, scores in steps:
            # Repeat the production neighborhood test with the very same noise.
            neighbors = a.unsqueeze(1) + trace["noise"]
            planner._clip_max_norms_(neighbors)
            pred = planner._run_unroll(trace["z"], neighbors)
            with torch.amp.autocast("cuda", enabled=False):
                local = planner.objective(_to_fp32_enc(pred), neighbors.float(), keepdims=False)
                mean_cost = float(local.float().mean())
            selected, cost = (b, center) if mean_cost > center else (a, best)
            cuts.append(dict(cost=cost, action=store_action(selected), best=best, center=center,
                             neighborhood=mean_cost, scores=scores.tolist(),
                             disagreement=float((a - b).square().mean().sqrt()),
                             tail_s=end - stamp))
    # Verify the original full pass before using any counterfactual.
    full = cuts[-1]
    assert full["action"] == store_action(trace["primary"])
    assert full["cost"] == meta["pre_restart_cost"]
    assert abs(full["neighborhood"] - trace["neighborhood"]) < 1e-5
    won = trace["retry_cost"] < full["cost"]
    assert won == meta["restart_improved"]
    assert store_action(action) == (retry_id if won else full["action"])
    # Independent simulator reset and replay on every episode.
    assert replay(action) == outcomes[store_action(action)]
    return dict(cuts=cuts, retry_action=retry_id, retry_cost=trace["retry_cost"],
                retry_s=retry_s, forced_s=elapsed, outcomes=outcomes,
                first=meta["iter0_min_cost"], median=float(trace["pool"].median()),
                initial_mean=float(trace["pool"][0]), cem_best=meta["cem_best_cost"],
                rounds=meta["cem_iters"] - spec["restart_cem_iters"],
                elite_handoff=meta["elite_handoff"], peak_gb=meta["peak_vram_gb"])


def worker(args):
    import torch
    import paired_eval as ev
    from manifests import train_dataset, train185_manifest

    uuid = os.environ["CUDA_VISIBLE_DEVICES"]
    assert any(g["uuid"] == uuid and g["idle"] for g in probe()["gpus"])

    def exclusive():
        if any(c[0] == uuid and c[1] != str(os.getpid()) for c in probe()["compute_processes"]):
            raise RuntimeError("Device no longer exclusive, discard unfinished trial")

    model = args.model
    spec = json.loads((ROOT / "experiments/configs" / (PUSHT_METHOD[model] + ".json")).read_text())
    cfg, val, prep, wm, env, agent, sdpa = ev.build_runtime(model, torch.device("cuda:0"))
    manifest = args.root / "manifests"
    train = train_dataset(prep)
    assert train185_manifest(train, val) == json.loads((manifest / "pusht_train185.json").read_text())
    assert fresh_windows(manifest) == json.loads((manifest / "pusht_fresh84.json").read_text())
    warm = json.loads((manifest / "pusht_dev21.json").read_text())[3]
    warm_bundle = ev.prepare_pusht_episode(cfg, val, prep, env, warm)
    ev.warmup_gpu(cfg, agent, wm, warm_bundle, warm, [spec], sdpa)

    def evaluate(bundle, ep):
        exclusive()
        trace = dict(steps=[])
        action, t, meta = ev.run_single_act_timed(cfg, agent, wm, bundle, ep, dict(spec, branch_trace=trace), sdpa)
        def replay(a):
            return ev.replay_pusht_action(cfg, prep, env, bundle, a)
        record = replay_trace(agent.planner, trace, meta, t, action, replay)
        for key in ("init_obs", "goal_obs"):
            record[key + "_sha256"] = digest(bundle[key]["visual"].cpu().contiguous().numpy().tobytes())
        exclusive()
        return record

    smoke = evaluate(warm_bundle, warm)
    print("Probe passed", model, len(smoke["cuts"]), len(smoke["outcomes"]), flush=True)
    if args.smoke:
        return
    for split in SPLITS:
        dataset = train if split == "train185" else val
        raw = (manifest / f"pusht_{split}.json").read_bytes()
        rows = json.loads(raw)[args.rank::args.workers]
        path = args.root / model / split / f"branch_{args.rank}of{args.workers}.jsonl"
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("x") as f:
            for ep in rows:
                bundle = ev.prepare_pusht_episode(cfg, dataset, prep, env, ep)
                record = evaluate(bundle, ep)
                record.update(episode=ep, model=model, spec=spec, split=split, manifest_sha256=digest(raw),
                              torch=torch.__version__, gpu=torch.cuda.get_device_name())
                print(json.dumps(record, separators=(",", ":"), allow_nan=False), file=f, flush=True)
                print(split, ep["ep_id"], len(record["outcomes"]), round(record["forced_s"], 3), flush=True)


def schedule(args):
    def launch(rank):
        label = "smoke" if args.smoke else f"rank_{rank}"
        base = args.root / args.model
        base.mkdir(parents=True, exist_ok=True)
        cmd = [sys.executable, "-u", str(Path(__file__).resolve()), str(args.root),
               "--model", args.model, "--rank", str(rank), "--workers", str(args.workers)]
        if args.smoke:
            cmd.append("--smoke")
        with idle_card(True) as uuid, (base / (label + ".log")).open("x") as log:
            env = dict(os.environ, JEPAWM_LOGS=str(args.root), CUDA_VISIBLE_DEVICES=uuid)
            p = subprocess.Popen(cmd, cwd=ROOT, env=env, stdout=log, stderr=subprocess.STDOUT)
            save(base / (label + ".launch.json"), dict(pid=p.pid, start=time.time()))
            rc = p.wait()
            (base / (label + ".exit")).write_text(f"{rc}\n")
            if rc:
                raise RuntimeError(f"{label} exited with {rc}")
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        list(pool.map(launch, range(1 if args.smoke else args.workers)))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("--model", choices=PUSHT_METHOD, required=True)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--rank", type=int)
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()
    args.root = args.root.resolve()
    if args.rank is None:
        schedule(args)
    else:
        worker(args)
