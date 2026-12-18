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

    init_distributed(port=port, rank_and_world_size=(rank, len(devices)))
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
    parser.add_argument("--selector", choices=["full", "random", "costgrad"])
    parser.add_argument("--tokens", type=int, default=128)
    parser.add_argument("--anchors", type=float, default=0.0, help="Fraction of COSTGRAD slots for coverage")
    parser.add_argument("--diagnose", action="store_true", help="Check sparse predictions on the first observation")
    parser.add_argument("--audit-ranks", action="store_true", help="Diagnose initial candidate pools only")
    parser.add_argument("--hand-guidance", action="store_true")
    args = parser.parse_args()
    if args.hand_guidance and (args.dataset, args.variant, args.selector) != ("metaworld", "reach-wall", "costgrad"):
        parser.error("--hand-guidance requires MetaWorld Reach-Wall with COSTGRAD")
    if args.audit_ranks and (args.selector != "costgrad" or args.gpus != 1 or args.smoke):
        parser.error("Rank audit requires single GPU COSTGRAD without smoke")
    if not 0 <= args.anchors < 1 or ((args.anchors or args.diagnose) and args.selector != "costgrad"):
        parser.error("Use --selector costgrad with 0 <= anchors < 1")
    if args.selector and (args.dataset in ("robocasa", "franka") or not 1 <= args.tokens <= 256):
        parser.error("Selector requires a simulated non-DROID benchmark and 1..256 tokens")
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
        check_requirements(args.dataset, cfg)
        devices = select_devices(args.gpus)
    except (ValueError, OSError, subprocess.SubprocessError) as exc:
        parser.exit(1, f"Preflight failed: {exc}\n")
    if args.check:
        print(f"Local requirements found; idle GPUs: {devices}")
        return
    if args.selector:
        cfg["token_eval"] = dict(method=args.selector, hand_guidance=args.hand_guidance, k=256 if args.selector == "full" else args.tokens,
                                 anchors=args.anchors, diagnose=args.diagnose, audit_ranks=args.audit_ranks)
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
