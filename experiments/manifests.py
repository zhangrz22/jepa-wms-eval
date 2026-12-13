"""Generate reproducible Push-T dev (21-traj) and val (96-ep, 8 logical ranks) manifests."""
import argparse
import hashlib
import json
import os
import random
import sys
from pathlib import Path

import torch

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "jepa-wms"))
sys.path.insert(0, str(REPO_ROOT / "jepa-wms/scripts"))

import benchmark
from evals.utils import make_datasets


def build_val96_manifest(dset, traj_len=31, seed=1, num_ranks=8, total_episodes=96, horizon=6):
    """Replicate eval.py (seed=1, 8 logical ranks, horizon_1000 seed_shift) exact sampling."""
    assert total_episodes % num_ranks == 0
    eps_per_rank = total_episodes // num_ranks
    seed_shift = horizon * 1000
    seq_lens = [int(dset.get_seq_length(i)) for i in range(len(dset))]
    entries = []
    ep_id = 0
    for rank in range(num_ranks):
        local_seed = seed + rank * seed_shift
        gen = torch.Generator(device="cpu")
        gen.manual_seed(local_seed)
        for ep_in_rank in range(eps_per_rank):
            ep_seed = (local_seed * local_seed + ep_in_rank * local_seed) % (2**32 - 2)
            max_offset = -1
            traj_id = -1
            while max_offset < 0:
                traj_id = int(torch.randint(low=0, high=len(dset), size=(1,), generator=gen).item())
                max_offset = seq_lens[traj_id] - traj_len
            offset = int(torch.randint(low=0, high=max_offset + 1, size=(1,), generator=gen).item())
            # Deterministic per-episode planning RNG seed so 1/2/4/8 GPUs yield identical draws
            plan_seed = (local_seed * 1009 + ep_in_rank * 9176 + 17) % (2**31 - 1)
            entries.append(
                {
                    "ep_id": ep_id,
                    "split": "val96",
                    "rank": rank,
                    "ep_in_rank": ep_in_rank,
                    "local_seed": local_seed,
                    "ep_seed": ep_seed,
                    "plan_seed": plan_seed,
                    "traj_id": traj_id,
                    "offset": offset,
                    "traj_len": traj_len,
                    "seq_length": seq_lens[traj_id],
                }
            )
            ep_id += 1
    return entries


def build_dev21_manifest(dset, val96_entries, traj_len=31, dev_seed=2026):
    """Build 21 independent segments (one per val trajectory), avoiding val96 offsets when possible."""
    used_offsets = {}
    for e in val96_entries:
        used_offsets.setdefault(e["traj_id"], set()).add(e["offset"])
    gen = torch.Generator(device="cpu")
    gen.manual_seed(dev_seed)
    seq_lens = [int(dset.get_seq_length(i)) for i in range(len(dset))]
    entries = []
    for traj_id in range(len(dset)):
        max_offset = seq_lens[traj_id] - traj_len
        assert max_offset >= 0, f"Trajectory {traj_id} too short ({seq_lens[traj_id]} < {traj_len})"
        candidates = [o for o in range(max_offset + 1) if o not in used_offsets.get(traj_id, set())]
        if candidates:
            pick = int(torch.randint(low=0, high=len(candidates), size=(1,), generator=gen).item())
            offset = candidates[pick]
        else:
            offset = int(torch.randint(low=0, high=max_offset + 1, size=(1,), generator=gen).item())
        ep_seed = (dev_seed * dev_seed + traj_id * dev_seed) % (2**32 - 2)
        plan_seed = (dev_seed * 1009 + traj_id * 9176 + 31) % (2**31 - 1)
        entries.append(
            {
                "ep_id": traj_id,
                "split": "dev21",
                "rank": 0,
                "ep_in_rank": traj_id,
                "local_seed": dev_seed,
                "ep_seed": ep_seed,
                "plan_seed": plan_seed,
                "traj_id": traj_id,
                "offset": offset,
                "traj_len": traj_len,
                "seq_length": seq_lens[traj_id],
            }
        )
    return entries


def main96_manifest(dset):
    """Keep the original main split, task ordering and both seeds."""
    data = json.loads((REPO_ROOT / "research/pusht_recovery/validation.json").read_text())
    digest = hashlib.sha256((Path(dset.data_path) / "seq_lengths.pkl").read_bytes()).hexdigest()
    if digest != data["seq_lengths_sha256"] or data["split"] != "val" or data["segment_frames"] != 31:
        raise ValueError("Push-T validation dataset does not match main")
    rows = []
    for task in data["tasks"]:
        traj = task["trajectory_id"]
        length = int(dset.get_seq_length(traj))
        if task["task_id"] != len(rows) or not 0 <= task["offset"] <= length - 31:
            raise ValueError(f"Bad main task {task}")
        rows.append(dict(ep_id=task["task_id"], split="main96", traj_id=traj, offset=task["offset"],
                         ep_seed=task["environment_seed"], plan_seed=task["planning_seed"],
                         traj_len=31, seq_length=length))
    if len(rows) != 96:
        raise ValueError("Incomplete main validation manifest")
    return rows


def train_dataset(preprocessor):
    from app.plan_common.datasets.pusht_dset import PushTDataset
    return PushTDataset(data_path=Path(os.environ["JEPAWM_DSET"]) / "pusht_noise/train",
                        transform=preprocessor.transform)


def train185_manifest(train, val):
    """One new rollout per initial state, excluding archived planning task IDs."""
    used = set()
    archives = ("cem_interventions/tasks", "precision_stress/confirmation", "precision_stress/tasks",
                "pusht_recovery/development", "pusht_recovery/schedule_development",
                "selective_extension/confirmation", "selective_extension/development")
    for path in archives:
        tasks = json.loads((REPO_ROOT / f"research/{path}.json").read_text())
        if isinstance(tasks, dict):
            assert tasks["split"] == "train"
            tasks = tasks["tasks"]
        used.update(t["trajectory_id"] for t in tasks)
    starts = [tuple(x) for x in train.states[:, 0, :5].tolist()]
    val_starts = {tuple(x) for x in val.states[:, 0, :5].tolist()}
    if len(train) != 18685 or len(set(starts)) != 185 or set(starts) & val_starts:
        raise ValueError("Unexpected Push-T source groups")
    seen = {starts[i] for i in used}
    groups = {}
    for i, start in enumerate(starts):
        if i not in used and train.get_seq_length(i) >= 31:
            groups.setdefault(start, []).append(i)
    rng = random.Random(20261213)
    origins = list(groups)
    rng.shuffle(origins)
    rows = []
    for i, key in enumerate(origins):
        traj = rng.choice(groups[key])
        length = int(train.get_seq_length(traj))
        rows.append(dict(ep_id=i, split="train185", traj_id=traj, offset=rng.randrange(length - 30),
                         ep_seed=2700000+i, plan_seed=2800000+i, traj_len=31, seq_length=length,
                         seen_origin=key in seen))
    assert len(rows) == 185 and sum(not row["seen_origin"] for row in rows) == 18
    return rows


def main():
    parser = argparse.ArgumentParser()
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--main96", action="store_true", help="Convert only the original main validation manifest")
    group.add_argument("--train185", action="store_true", help="Separate train-split planner stress test")
    parser.add_argument("--val-seed", type=int, default=1,
                        help="Non-default seeds generate validation data only, leaving dev21 intact.")
    parser.add_argument(
        "--out_dir", type=Path,
        default=str(Path(os.environ.get("JEPAWM_LOGS", REPO_ROOT / "logs")) / "manifests"),
    )
    args = parser.parse_args()
    args.out_dir = args.out_dir.resolve()
    benchmark.configure_paths()
    os.chdir(REPO_ROOT / "jepa-wms")
    cfg = benchmark.config_for("pusht", "dino-wm")
    dset, prep = make_datasets(cfg["model_kwargs"]["data"], cfg["model_kwargs"]["data_aug"], world_size=1, rank=0)
    if args.train185:
        args.out_dir.mkdir(parents=True, exist_ok=True)
        path = args.out_dir / "pusht_train185.json"
        path.write_text(json.dumps(train185_manifest(train_dataset(prep), dset), indent=2))
        print(f"Wrote {path} (185 distinct initial states)")
        return
    if args.main96:
        args.out_dir.mkdir(parents=True, exist_ok=True)
        path = args.out_dir / "pusht_main96.json"
        path.write_text(json.dumps(main96_manifest(dset), indent=2))
        print(f"Wrote {path} (96 original main tasks)")
        return
    traj_len = cfg["model_kwargs"]["data"]["custom"]["frameskip"] * cfg["task_specification"]["goal_H"] + 1
    val96 = build_val96_manifest(dset, traj_len=traj_len, seed=args.val_seed)

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    val_path = out_dir / f"pusht_val96_seed{args.val_seed}_r8.json"
    val_path.write_text(json.dumps(val96, indent=2))
    if args.val_seed != 1:
        print(f"Wrote {val_path} ({len(val96)} episodes)")
        return
    dev21 = build_dev21_manifest(dset, val96, traj_len=traj_len)
    dev_path = out_dir / "pusht_dev21.json"
    dev_path.write_text(json.dumps(dev21, indent=2))

    traj_counts = {}
    for e in val96:
        traj_counts[e["traj_id"]] = traj_counts.get(e["traj_id"], 0) + 1
    overlap = sum(
        1 for d in dev21 if any(v["traj_id"] == d["traj_id"] and v["offset"] == d["offset"] for v in val96)
    )
    print(f"Wrote {val_path} ({len(val96)} eps across {len(traj_counts)} trajectories)")
    print(f"Wrote {dev_path} ({len(dev21)} eps, exact-offset overlap with val96: {overlap}/21)")


if __name__ == "__main__":
    main()
