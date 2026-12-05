"""Run fixed paired Push-T tasks with the baseline or experimental candidate screen."""
import argparse
import hashlib
import json
import os
import sys
from pathlib import Path
from time import perf_counter

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1] / "jepa-wms"
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))
from benchmark import configure_paths
from benchmark import config_for, select_devices


def digest(tensor):
    return hashlib.sha256(tensor.detach().cpu().contiguous().numpy().tobytes()).hexdigest()


def load_model(split):
    import torch
    from omegaconf import OmegaConf
    from app.plan_common.datasets.pusht_dset import PushTDataset
    from evals.utils import make_datasets
    from evals.simu_env_planning.eval import init_module
    from evals.simu_env_planning.planning.common.parser import parse_cfg
    from evals.simu_env_planning.planning.utils import set_seed

    raw = config_for("pusht", "dino-wm")
    raw["logging"]["tqdm_silent"] = True
    cfg = parse_cfg(OmegaConf.create(dict(raw, work_dir=".")))
    cfg.rank, cfg.world_size, cfg.local_seed, cfg.device = 0, 1, 1, "cuda:0"
    cfg.frameskip = cfg.model_kwargs.data.custom.frameskip
    set_seed(cfg.meta.seed)
    kw = raw["model_kwargs"]
    dset, preprocessor = make_datasets(kw["data"], kw["data_aug"])
    if split == "train":
        train = Path(os.environ["JEPAWM_DSET"]) / "pusht_noise/train"
        dset = PushTDataset(data_path=train, transform=preprocessor.transform)
    elif split != "val":
        raise ValueError(split)
    model = init_module(folder=raw["folder"], checkpoint=kw["checkpoint"], module_name=kw["module_name"],
                        model_kwargs=kw["pretrain_kwargs"], device=torch.device("cuda:0"), cfgs_data=kw["data"],
                        wrapper_kwargs=kw["wrapper_kwargs"], action_dim=dset.action_dim, proprio_dim=dset.proprio_dim,
                        preprocessor=preprocessor)
    return cfg, dset, preprocessor, model


def prepare_task(cfg, dset, agent, env, task):
    from evals.simu_env_planning.planning.plan_evaluator import PlanEvaluator
    from evals.utils import prepare_obs

    class FixedSegmentEvaluator(PlanEvaluator):
        def sample_traj_segment_from_dset(self, cfg, agent, traj_len, **kwargs):
            start = task["offset"]
            frames = range(start, start + traj_len)
            obs, actions, states, _, info = dset.get_frames(task["trajectory_id"], frames)
            return obs, states.numpy(), actions[:-1], info

    evaluator = FixedSegmentEvaluator(cfg, agent)
    seed = task["environment_seed"]
    env.reset(seed=seed, task_idx=0)
    env.seed(seed)
    initial, goal, _, _ = evaluator.set_episode(cfg, agent, env, ep_seed=seed, task_idx=0)
    return (prepare_obs(cfg.task_specification.obs, initial), prepare_obs(cfg.task_specification.obs, goal),
            evaluator.state_g)


def run(args, card):
    import torch
    from einops import rearrange
    from evals.simu_env_planning.envs.init import make_env
    from evals.simu_env_planning.planning.gc_agent import GC_Agent
    from screen import install

    torch.set_num_threads(4)
    manifest = json.loads(args.manifest.read_text())
    cfg, ds, pp, model = load_model(manifest["split"])
    assert hashlib.sha256((ds.data_path / "seq_lengths.pkl").read_bytes()).hexdigest() == manifest["seq_lengths_sha256"]
    if any(task_id >= len(manifest["tasks"]) for task_id in args.tasks):
        raise ValueError(f"Task ID exceeds manifest length {len(manifest['tasks'])}")
    if cfg.frameskip * cfg.planner.horizon + 1 != manifest["segment_frames"]:
        raise ValueError("Task segment length differs from the planning configuration")
    manifest_hash = hashlib.sha256(args.manifest.read_bytes()).hexdigest()
    env = make_env(cfg)
    try:
        for number, task_id in enumerate(args.tasks):
            task = manifest["tasks"][task_id]
            if task["task_id"] != task_id:
                raise ValueError("Invalid task ID in manifest")
            folder = args.output / args.method / f"task_{task_id:04}"
            folder.mkdir(parents=True, exist_ok=True)
            dst = folder / "result.json"
            if dst.exists():
                raise FileExistsError(dst)
            cfg.local_seed = task["planning_seed"]
            agent = GC_Agent(cfg, model, ds, pp)
            obs, target, goal = prepare_task(cfg, ds, agent, env, task)
            if number == 0:
                warm = GC_Agent(cfg, model, ds, pp)
                warm.planner.iterations = 2
                warm.set_goal(target)
                warm.act(obs, steps_left=cfg.planner.horizon)
                torch.cuda.synchronize()
                del warm
            agent.set_goal(target)
            torch.cuda.synchronize()
            start = perf_counter()
            install(agent.planner, args.method, 51000 + task_id * 10)
            action = agent.act(obs, steps_left=cfg.planner.horizon)
            torch.cuda.synchronize()
            elapsed = perf_counter() - start
            physical = pp.denormalize_actions(rearrange(action, "t (f d) -> (t f) d", d=env.action_dim))
            _, _, _, infos = env.step_multiple(physical)
            final = infos[-1]["state"]
            result = dict(task, method=args.method, split=manifest["split"], manifest_sha256=manifest_hash, decision_seconds=elapsed,
                          gpu=card, action_sha256=digest(action), success=bool(env.eval_state(goal, final)["success"]),
                          initial_frame_sha256=digest(obs["visual"]), goal_frame_sha256=digest(target["visual"]),
                          goal_state=goal.tolist(), final_state=final.tolist(), action=action.tolist())
            tmp = dst.with_suffix(".tmp")
            tmp.write_text(json.dumps(result, allow_nan=False, indent=2))
            tmp.replace(dst)
            print(f"task={task_id} seconds={elapsed:.2f} success={result['success']}  {dst}", flush=True)
    finally:
        env.close()


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("method", choices=["dense","random","anchor","dct","dc_only","projection","history_dct","early_dc","late_dc","early_random","late_random","uniform140"])
    p.add_argument("--tasks", type=int, nargs="+", default=[0])
    p.add_argument("--manifest", type=Path, default=HERE / "development.json")
    p.add_argument("--output", type=Path, required=True)
    args = p.parse_args()
    args.output = args.output.resolve()
    args.manifest = args.manifest.resolve()
    if min(args.tasks) < 0 or len(set(args.tasks)) != len(args.tasks):
        p.error("Task IDs must be distinct nonnegative integers")
    configure_paths()
    card = select_devices(1)[0]
    import fcntl
    with open(f"/tmp/pusht-{card['uuid']}.lock","a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        if select_devices(1)[0]["uuid"] != card["uuid"]:
            raise RuntimeError("GPU availability changed")
        os.environ["CUDA_VISIBLE_DEVICES"] = card["uuid"]
        os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
        os.environ.setdefault("MKL_NUM_THREADS", "1")
        run(args, card)
