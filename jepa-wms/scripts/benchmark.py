"""Run the released JEPA-WMs planning configurations on local RTX 3090s."""
import argparse
import importlib
import os
import subprocess
import sys
from datetime import datetime
from pathlib import Path

import yaml

from pusht_gpu_utils import BASE, probe

ROOT = BASE / "jepa-wms"
CONFIGS = ROOT / "configs/evals/simu_env_planning"
ENVIRONMENTS = {
    "pusht": "pt", "pointmaze": "mz", "wall": "wall", "metaworld": "mw",
    "robocasa": "rcasa_custom", "franka": "droid",
}


def configure_paths():
    for key, path in {
        "JEPAWM_HOME": BASE, "JEPAWM_DSET": BASE / "datasets", "JEPAWM_LOGS": BASE / "logs",
        "JEPAWM_CKPT": BASE / "checkpoints", "DINOV2_LOCAL_REPO": BASE / "third_party/dinov2",
    }.items():
        os.environ.setdefault(key, str(path))
    os.environ.setdefault("JEPAWM_OSSCKPT", os.environ["JEPAWM_CKPT"])
    for key, value in {"MUJOCO_GL": "egl", "SDL_VIDEODRIVER": "dummy",
                       "MPLBACKEND": "Agg", "OMP_NUM_THREADS": "4"}.items():
        os.environ.setdefault(key, value)


def config_for(dataset, model):
    family = "droid" if dataset in ("robocasa", "franka") else dataset
    stem = {"vj2ac": "vjepa2_ac_droid", "vj2ac_oss": "vjepa2_ac_oss"}.get(
        model, f"{model.replace('-', '_')}_{family}"
    )
    directory = CONFIGS / ENVIRONMENTS[dataset]
    matches = list(directory.glob(f"{model}/*.yaml"))
    if len(matches) != 1:
        choices = ", ".join(sorted(p.name for p in directory.iterdir() if p.is_dir()))
        raise ValueError(f"{dataset} supports: {choices}")
    cfg = yaml.safe_load(matches[0].read_text())
    cfg["model_kwargs"]["checkpoint"] = str(Path(os.environ["JEPAWM_CKPT"]) / f"{stem}.pth.tar")
    cfg["model_kwargs"]["pretrain_kwargs"]["heads_cfg"] = {}
    cfg["planner"]["decode_each_iteration"] = False
    cfg["logging"]["optional_plots"] = False
    if dataset == "franka":
        # make_datasets builds a training loader but evaluates only val_traj_dataset.
        data = cfg["model_kwargs"]["data"]
        val = data["validation"]
        data["datasets"] = list(val["val_datasets"])
        data["droid"]["camera_views"] = val["val_dataset_camera_views"]
        data["droid"]["dataset_fpcs"] = val["val_dataset_fpcs"]
    return cfg


def check_requirements(dataset, cfg):
    from src.utils.cluster import dataset_paths

    model = cfg["model_kwargs"]
    paths = [Path(model["checkpoint"])]
    data = model["data"]
    for name in data["datasets"] + (data["validation"].get("val_datasets") or []):
        paths.append(Path(dataset_paths()[name]))
    encoder = model["pretrain_kwargs"]["visual_encoder"]
    if encoder["enc_version"].startswith("dinov3"):
        name = encoder["enc_version"]
        paths.extend([
            Path(os.environ["JEPAWM_HOME"]) / "dinov3/hubconf.py",
            Path(os.environ["JEPAWM_OSSCKPT"]) / "dinov3" / f"{name}_pretrain_lvd1689m-7c1da9a5.pth",
        ])
    elif encoder.get("pretrain_enc_path"):
        paths.append(Path(os.path.expandvars(encoder["pretrain_enc_path"])))
    elif encoder["enc_version"].startswith("dinov2"):
        paths.append(Path(os.environ["DINOV2_LOCAL_REPO"]) / "hubconf.py")
    modules = {"pointmaze": "pointmaze_gym_wrap", "metaworld": "metaworld", "robocasa": "robocasa"}
    problems = [f"Missing {path}" for path in paths if not path.exists()]
    if dataset in modules:
        try:
            importlib.import_module(f"evals.simu_env_planning.envs.{modules[dataset]}")
        except Exception as exc:
            problems.append(f"{dataset} simulator: {exc}")
    if problems:
        raise ValueError("\n".join(problems))


def select_devices(count):
    allowed = os.environ.get("CUDA_VISIBLE_DEVICES")
    visible = None if allowed is None else allowed.split(",")
    cards = [g for g in probe()["gpus"] if g["idle"] and g["name"].endswith("RTX 3090")
             and (visible is None or str(g["index"]) in visible or g["uuid"] in visible)]
    if len(cards) < count:
        raise ValueError(f"Requested {count} idle RTX 3090 GPUs, found {len(cards)}")
    return cards[:count]


def worker(rank, devices, filename, port):
    # mujoco-py reads GPUS as an integer physical render device; CUDA accepts UUIDs.
    os.environ["GPUS"] = str(devices[rank]["index"])
    cuda_devices = [card["uuid"] for card in devices]
    os.environ["CUDA_VISIBLE_DEVICES"] = cuda_devices[rank]
    # Each child owns one visible card, including when launched inside a scheduler shell.
    os.environ.update(RANK=str(rank), WORLD_SIZE=str(len(devices)), LOCAL_RANK="0")
    os.environ.pop("SLURM_LOCALID", None)
    sys.path.insert(0, str(ROOT))
    from evals.main import parser, process_main
    from src.utils.distributed import init_distributed
    import torch.distributed as dist

    # Another independent worker can bind the port between selection and spawn.
    for attempt in range(4):
        try:
            init_distributed(port=port, rank_and_world_size=(rank, len(devices)))
            break
        except RuntimeError as exc:
            if len(devices) != 1 or "EADDRINUSE" not in str(exc) or attempt == 3:
                raise
            port = None  # init_distributed chooses a new single-rank port

    try:
        process_main(parser.parse_args([]), rank, filename, len(devices), cuda_devices)
    finally:
        dist.destroy_process_group()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dataset", choices=ENVIRONMENTS)
    parser.add_argument("model", choices=["dino-wm", "jepa-wm", "vj2ac", "vj2ac_oss"])
    parser.add_argument("--check", action="store_true", help="check local requirements and idle GPUs, then exit")
    parser.add_argument("--smoke", action="store_true", help="single-GPU quick_debug integration run")
    parser.add_argument("--variant", help="run one released task variant")
    parser.add_argument("--gpus", type=int, default=1)
    parser.add_argument("--planner", choices=["cem", "original-cem", "optcem", "optcem-spectral", "mppi", "gradcem", "fixed-hybrid", "spectral-short"], default="cem")
    parser.add_argument("--timing-four", action="store_true")
    args = parser.parse_args()
    if args.timing_four and (args.planner != "original-cem" or args.smoke or args.gpus != 1):
        parser.error("Timing requires one GPU and full-budget original-cem")
    if args.gpus < 1:
        parser.error("--gpus must be positive")
    if args.smoke and args.gpus != 1:
        parser.error("--smoke runs one episode per variant and requires one GPU")
    configure_paths()
    if args.dataset == "metaworld":
        runtime = Path(sys.prefix) / "opt/metaworld-runtime"
        if runtime.is_dir():
            sys.path.insert(0, str(runtime))
    os.chdir(ROOT)
    try:
        cfg = config_for(args.dataset, args.model)
        if args.planner in ("original-cem", "optcem", "optcem-spectral", "mppi", "gradcem", "fixed-hybrid", "spectral-short"):
            if args.model not in ("jepa-wm", "dino-wm") or args.dataset not in ("pusht", "pointmaze", "wall", "metaworld"):
                parser.error("Unsupported optimized CEM combination")
            sys.path.insert(0, str(BASE))
            cfg["optcem"] = {"dtype": "fp32", "compile_mode": "default"}
            if args.planner in ("fixed-hybrid", "spectral-short"):
                from research.optcem.ablation import configure
                guided = args.dataset == "metaworld"
                if guided and (args.variant != "reach-wall"
                               or os.getenv("JEPA_REACH_GUIDE") != "1"):
                    parser.error("Use guided ablations with --variant reach-wall and JEPA_REACH_GUIDE=1")
                configure(cfg, args.planner, args.model, reach_wall=guided)
            if args.planner == "original-cem":
                cfg["optcem"]["arm"] = "original-cem"
                if args.timing_four:
                    cfg["meta"]["eval_episodes"] = 4
            if args.planner == "gradcem":
                cfg["optcem"]["gradcem"] = {"chunk": 10, "lr": 0.1}
                cfg["planner"].update(num_samples=100, num_elites=20, iterations=10)
            if args.planner == "mppi":
                cfg["planner"].update(planner_name="mppi", max_std=2.0, temperature=0.5)
            if args.planner == "optcem-spectral":
                cfg["optcem"]["spectral_frames"] = 5
        check_requirements(args.dataset, cfg)
        devices = select_devices(args.gpus)
        if args.planner in ("fixed-hybrid", "spectral-short") and any(d["index"] not in (6,7,8,9) for d in devices):
            parser.error("Ablations restricted to GPUs 6-9")
    except (ValueError, OSError, subprocess.SubprocessError) as exc:
        parser.exit(1, f"Preflight failed: {exc}\n")
    if args.check:
        print(f"Local requirements found; idle GPUs: {devices}")
        return
    if args.smoke:
        cfg["meta"]["quick_debug"] = True
    folder = Path(os.environ["JEPAWM_LOGS"]) / args.dataset / args.model / datetime.now().strftime("%Y%m%d-%H%M%S-%f")
    if args.smoke:
        folder = folder.with_name(folder.name + "-smoke")
    folder.mkdir(parents=True)
    cfg.update(folder=str(folder), tasks_per_node=args.gpus, tag="evaluation")
    from evals.simu_env_planning.run_eval_grid import ENV_PRESETS
    from torch.multiprocessing import spawn
    from src.utils.distributed import get_free_port

    preset = ENV_PRESETS[{"franka": "droid", "pointmaze": "maze"}.get(args.dataset, args.dataset)]
    print(f"GPUs {devices}, results {folder}", flush=True)
    variants = preset["variants"]
    if args.variant:
        variants = [v for v in variants if v[0] == args.variant]
        if not variants:
            parser.error(f"Unknown variant {args.variant} for {args.dataset}")
    for index, variant in enumerate(variants):
        if index:
            devices = select_devices(args.gpus)
        preset["apply_variant"](cfg, variant)
        cfg["tag"] = variant[0]
        # Create the shared output before the workers enter the upstream evaluator.
        (folder / "simu_env_planning" / cfg["tag"]).mkdir(parents=True)
        filename = folder / f"{cfg['tag']}.yaml"
        filename.write_text(yaml.safe_dump(cfg, sort_keys=False))
        spawn(worker, args=(devices, str(filename), get_free_port()), nprocs=len(devices))


if __name__ == "__main__":
    sys.path.insert(0, str(ROOT))
    main()
