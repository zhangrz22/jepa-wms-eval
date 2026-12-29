"""Verify that the shared Push-T runner reconstructs main's tasks on CPU."""
import argparse
import json
import os
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch

import paired_eval as ev
from evals.simu_env_planning.envs.init import make_env
from evals.utils import make_datasets
from manifests import main96_manifest, train_dataset, train185_manifest
from research.pusht_recovery.run import digest, prepare_task


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--first", action="store_true")
    parser.add_argument("--train185", action="store_true")
    args = parser.parse_args()
    out = args.out.resolve()
    torch.set_num_threads(1)
    ev.benchmark.configure_paths()
    os.chdir(ev.REPO_ROOT / "jepa-wms")
    data = ev.benchmark.config_for("pusht", "dino-wm")
    mk = data["model_kwargs"]
    ds, prep = make_datasets(mk["data"], mk["data_aug"], world_size=1, rank=0)
    cfg = ev.parse_cfg(ev.OmegaConf.create(dict(data, work_dir=".")))
    cfg.frameskip = mk["data"]["custom"]["frameskip"]
    cfg.rank, cfg.world_size, cfg.device = 0, 1, "cpu"
    env = make_env(cfg)
    if args.train185:
        train = train_dataset(prep)
        episodes = train185_manifest(train, ds)
        ds = train
        tasks = [dict(trajectory_id=e["traj_id"], offset=e["offset"], environment_seed=e["ep_seed"])
                 for e in episodes]
    else:
        tasks = json.loads((ev.REPO_ROOT / "research/pusht_recovery/validation.json").read_text())["tasks"]
        episodes = main96_manifest(ds)
    if args.first:
        episodes = episodes[:1]
    with out.open("x") as f:
        for ep in episodes:
            t = tasks[ep["ep_id"]]
            old_start, old_goal, old_state = prepare_task(cfg, ds, SimpleNamespace(preprocessor=prep), env, t)
            bundle = ev.prepare_pusht_episode(cfg, ds, prep, env, ep)
            for old, key in ((old_start, "init_obs"), (old_goal, "goal_obs")):
                for field in ("visual", "proprio"):
                    if not torch.equal(old[field], bundle[key][field]):
                        raise ValueError(f"{ep['ep_id']}: mismatch in {key}.{field}")
            np.testing.assert_array_equal(old_state, bundle["state_g"])
            actions = ds.actions[ep["traj_id"], ep["offset"]:ep["offset"] + 30]
            replay = ev.replay_pusht_action(cfg, prep, env, bundle, actions.reshape(6, 10))
            assert replay["success"] and replay["state_dist"] == 0
            row = dict(**ep, init_obs_sha256=digest(old_start["visual"]), goal_obs_sha256=digest(old_goal["visual"]),
                       demo_state_dist=replay["state_dist"])
            print(json.dumps(row, allow_nan=False), file=f, flush=True)
    env.close()
    print(f"Matched {len(episodes)} inputs, goals and demonstration rollouts")


if __name__ == "__main__":
    main()
