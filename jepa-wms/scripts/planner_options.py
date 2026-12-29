"""Planner options for the released simulator. Config resolution never loads a GPU."""
import json
import os

import yaml

from pusht_gpu_utils import BASE

OPTIMIZED = ("original-cem", "optcem", "optcem-spectral", "mppi", "gradcem", "cem-gd",
             "fixed-hybrid", "spectral-short", "spar", "spar-short")


def add_options(parser):
    parser.add_argument("--planner", choices=("cem", "icem", "grasp", "adaptive", *OPTIMIZED), default="cem")
    parser.add_argument("--timing-four", action="store_true", help="Historical four-call Original CEM timing sample")
    parser.add_argument("--icem-profile", choices=("original", "fast", "balanced", "initial150"), default="original")
    parser.add_argument("--no-hand-guidance", action="store_true")
    parser.add_argument("--mw-profile", choices=["warm100", "cold70", "warm70", "warm50"])
    parser.add_argument("--mw-dev12", action="store_true")
    parser.add_argument("--pusht-profile", choices=["std80", "std120", "elite8"])
    parser.add_argument("--demo", choices=["reference", "warm", "restrict", "warm5", "average"])
    parser.add_argument("--episodes", type=int, default=3)
    parser.add_argument("--selector", choices=["full", "random", "costgrad"])
    parser.add_argument("--tokens", type=int, default=128)
    parser.add_argument("--anchors", type=float, default=0.0, help="Fraction of COSTGRAD slots for coverage")
    parser.add_argument("--diagnose", action="store_true", help="Check sparse predictions on the first observation")
    parser.add_argument("--audit-ranks", action="store_true", help="Diagnose initial candidate pools only")
    parser.add_argument("--hand-guidance", action="store_true")


def configure_planner(cfg, args, parser):
    planner = args.planner
    paper = planner in ("spar", "spar-short")
    if args.icem_profile != "original" and planner != "icem":
        parser.error("--icem-profile requires --planner icem")
    if args.selector and (args.demo or planner != "cem"):
        parser.error("--selector requires plain CEM without --demo")
    if args.episodes != 3 and not args.demo:
        parser.error("--episodes is for --demo")
    if args.tokens != 128 and args.selector not in ("random", "costgrad"):
        parser.error("--tokens requires a sparse selector")
    if planner != "cem" and args.dataset in ("robocasa", "franka"):
        parser.error("Use --planner cem for multi-view tasks")
    if args.timing_four and (planner != "original-cem" or args.smoke or args.gpus != 1
                             or args.dataset == "metaworld"):
        parser.error("--timing-four requires full-budget single-GPU open-loop original-cem")
    if paper and args.dataset == "metaworld" and args.variant is None:
        args.variant = "reach-wall"
    guide = args.hand_guidance or os.getenv("JEPA_REACH_GUIDE") == "1"
    if paper and args.dataset == "metaworld":
        guide = True
    if guide and ((args.dataset, args.variant) != ("metaworld", "reach-wall") or
                  (planner not in (*OPTIMIZED, "icem") and args.selector != "costgrad")):
        parser.error("Hand feedback requires Reach-Wall with a supported planner")
    if args.pusht_profile and (args.dataset, args.model, args.planner, args.gpus) != ("pusht", "jepa-wm", "adaptive", 1):
        parser.error("--pusht-profile requires single-GPU pusht jepa-wm --planner adaptive")
    if (args.mw_profile or args.mw_dev12) and (not args.no_hand_guidance or args.smoke or args.gpus != 1):
        parser.error("MetaWorld profiles require single-GPU no-guidance evaluation")
    if args.no_hand_guidance and (args.planner != "adaptive" or args.dataset != "metaworld"):
        parser.error("--no-hand-guidance requires MetaWorld and --planner adaptive")
    if args.planner == "adaptive":
        if args.model not in ("jepa-wm", "dino-wm") or args.dataset not in ("wall", "pointmaze", "pusht", "metaworld"):
            parser.error("Unsupported adaptive combination")
        if args.dataset == "metaworld" and args.variant not in ("reach", "reach-wall"):
            parser.error("Specify --variant reach or reach-wall")
    if args.audit_ranks and (args.selector != "costgrad" or args.gpus != 1 or args.smoke):
        parser.error("Rank audit requires single GPU COSTGRAD without smoke")
    if not 0 <= args.anchors < 1 or ((args.anchors or args.diagnose) and args.selector != "costgrad"):
        parser.error("Use --selector costgrad with 0 <= anchors < 1")
    if args.selector and (args.dataset in ("robocasa", "franka") or not 1 <= args.tokens <= 256):
        parser.error("Selector requires a simulated non-DROID benchmark and 1..256 tokens")
    if args.selector:
        cfg["token_eval"] = dict(method=args.selector, hand_guidance=guide, k=256 if args.selector == "full" else args.tokens,
                                 anchors=args.anchors, diagnose=args.diagnose, audit_ranks=args.audit_ranks)
    if args.demo:
        if args.planner != "cem" or args.smoke or args.gpus != 1 or not 1 <= args.episodes <= 96:
            parser.error("DemoProp requires single-GPU CEM and 1-96 episodes")
        if args.demo == "average" or (args.demo == "restrict" and args.dataset == "metaworld"):
            if args.dataset != "metaworld" or args.variant not in ("reach", "reach-wall"):
                parser.error("MetaWorld DemoProp requires a MetaWorld reach variant")
        elif args.dataset != "pusht" and not (args.demo in ("warm", "restrict") and args.dataset in ("wall", "pointmaze")):
            parser.error("Unsupported DemoProp combination")
        cfg["demo"] = args.demo
        cfg["meta"]["eval_episodes"] = args.episodes
        if args.demo == "warm5":
            cfg["planner"]["iterations"] = 5

    if planner in ("icem", "grasp"):
        root = BASE / "research" / planner
        cfg["planner"].update(yaml.safe_load((root / "planner.yaml").read_text()))
        if args.icem_profile != "original":
            cfg["planner"].update(yaml.safe_load((root / f"{args.icem_profile}.yaml").read_text()))
        if planner == "icem":
            cfg["hand_guidance"] = guide
        elif args.smoke:
            cfg["planner"].update(opt_steps=2, gd_interval=2, gd_opt_steps=1)
    if planner in OPTIMIZED:
        cfg["optcem"] = {"dtype": "fp32", "compile_mode": "default", "guidance": guide}
        if planner in ("fixed-hybrid", "spectral-short", "spar", "spar-short"):
            from research.optcem.ablation import configure
            if args.dataset == "metaworld" and not guide:
                parser.error("Use --variant reach-wall --hand-guidance for guided ablations")
            configure(cfg, planner, args.model, reach_wall=guide)
        elif planner == "original-cem":
            cfg["optcem"]["arm"] = planner
            if args.timing_four:
                cfg["meta"]["eval_episodes"] = 4
        elif planner == "cem-gd":
            cfg["optcem"]["arm"] = planner
            cfg["planner"].update(num_samples=3000, num_elites=300, iterations=5)
        elif planner == "gradcem":
            cfg["optcem"]["gradcem"] = {"chunk": 10, "lr": 0.1}
            cfg["planner"].update(num_samples=100, num_elites=20, iterations=10)
        elif planner == "mppi":
            cfg["planner"].update(planner_name="mppi", max_std=2.0, temperature=0.5)
        elif planner == "optcem-spectral":
            cfg["optcem"]["spectral_frames"] = 5
    if args.planner == "adaptive":
        preset_name = "spectral300" if args.model == "dino-wm" else "spectral150"
        if args.dataset == "metaworld":
            preset_name = "guide_spectral"
        cfg["adaptive"] = json.loads((BASE / "experiments/configs" / f"{preset_name}.json").read_text())
        # Leave fp32_objective unchanged: it also controls Adam incumbent selection.
        cfg["adaptive"].update(dtype="fp32", fp8_cem=False, restart_fp8_cem=False)
        if args.pusht_profile == "elite8":
            cfg["adaptive"]["cem_elites"] = 8
        elif args.pusht_profile:
            cfg["planner"]["var_scale"] = int(args.pusht_profile[3:]) / 100
        if args.no_hand_guidance:
            cfg["adaptive"].update(damp_reach=False, goal_feedback=False)
            if args.mw_profile:
                cfg["adaptive"]["warm_start"] = args.mw_profile.startswith("warm")
                cfg["planner"]["var_scale"] *= int(args.mw_profile[4:]) / 100
            if args.mw_dev12:
                cfg["meta"]["eval_episodes"] = 12
    if args.smoke:
        if planner in OPTIMIZED or planner == "adaptive":
            cfg["meta"]["eval_episodes"] = 1
        else:
            cfg["meta"]["quick_debug"] = True
