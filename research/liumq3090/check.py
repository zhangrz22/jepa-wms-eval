"""Validate all ten local jobs without reserving a GPU."""
import sys
from pathlib import Path

from dispatch import jobs

sys.path.insert(0, str(Path(sys.prefix) / "opt/metaworld-runtime"))
import benchmark
from evals.simu_env_planning.run_eval_grid import ENV_PRESETS
from research.liumq3090.agent import LocalAgent
from experiments.paired_eval_mw import damp_reach_actions

benchmark.configure_paths()
for name, args, count in jobs():
    dataset, model = args[:2]
    cfg = benchmark.config_for(dataset, model)
    benchmark.check_requirements(dataset, cfg)
    preset = ENV_PRESETS["maze" if dataset == "pointmaze" else dataset]
    variants = [v for v in preset["variants"] if "--variant" not in args or v[0] == args[args.index("--variant") + 1]]
    assert len(variants) == 1
    preset["apply_variant"](cfg, variants[0])
    custom = cfg["model_kwargs"]["data"]["custom"]
    assert custom["frameskip"] == 5 and custom["action_skip"] == 1
    print(name, cfg["task_specification"]["task"], cfg["planner"]["horizon"], count)
