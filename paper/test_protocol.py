"""Small CPU probes for the paper and legacy paths. No simulator or pretrained model."""
import argparse
from types import SimpleNamespace
from unittest.mock import patch

import pytest
import torch
from omegaconf import OmegaConf

import benchmark
from planner_options import add_options, configure_planner
from research.optcem.agent import LocalAgent


def resolve(task, model, *options):
    parser = argparse.ArgumentParser()
    parser.add_argument("--variant")
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--gpus", type=int, default=1)
    add_options(parser)
    args = parser.parse_args(options)
    args.dataset, args.model = task, model
    benchmark.configure_paths()
    cfg = benchmark.config_for(task, model)
    with patch.dict("os.environ", JEPA_REACH_GUIDE="0"):
        configure_planner(cfg, args, parser)
    return cfg


@pytest.mark.parametrize("model", ["dino-wm", "jepa-wm"])
@pytest.mark.parametrize("task", ["pusht", "pointmaze", "wall", "metaworld"])
def test_protocol(task, model):
    guided = task == "metaworld"
    width = 150 if guided else 300
    for name in ("spar", "spar-short"):
        cfg = resolve(task, model, "--planner", name)
        params, opt = cfg["planner"], cfg["optcem"]
        assert cfg["meta"]["eval_episodes"] == (48 if guided else 96)
        assert cfg["meta"]["seed"] == 1
        assert opt["guidance"] == guided and opt["protocol"] == name
        assert opt["project"] and opt["dtype"] == "fp32"
        assert params["iterations"] == 5 and params["var_scale"] == 1
        assert (params["num_samples"], params["num_elites"]) == (width, width // 30)
        if name == "spar-short":
            assert "hybrid" not in opt and opt["spectral_frames"] == 5
            continue
        spec = opt["hybrid"]
        assert not spec["fp8_cem"] and not spec["restart_fp8_cem"]
        assert spec["cem_iters_min"] == spec["cem_iters_max"] == spec["restart_cem_iters"] == 5
        assert spec["cem_samples"] == width and spec["cem_elites"] == width // 30
        assert spec["adam_steps"] == spec["restart_adam_steps"] == 10
        assert spec["restart_plateau_ratio"] == .45
        assert spec["adam_k"] == spec["smooth_check_k"] == 8
        assert spec["smooth_check_sigma"] == .04 and spec["handoff_elite_ratio"] is None


@pytest.mark.parametrize("task,dim,offset", [("pusht", 2, 0.), ("wall", 2, 1.), ("metaworld", 4, 1.)])
def test_search_with_differentiable_surrogate(task, dim, offset):
    # Exercise the actual agent installation, first pass, projection, Adam and retry.
    cfg = resolve(task, "jepa-wm", "--planner", "spar")
    cfg.update(local_seed=1, device="cpu", action_ratio=5, action_dim=dim)
    cfg = OmegaConf.create(cfg)
    cfg.optcem.hybrid.fast_pred = False
    model = torch.nn.Module()
    model.model = torch.nn.Module()
    model.model.predictor = torch.nn.Identity()
    model.action_dim, model.decode_unroll = 5 * dim, None
    batches = []

    def unroll(z, act_suffix):
        batches.append(act_suffix.detach().clone())
        return act_suffix

    model.unroll = unroll
    prep = SimpleNamespace(normalize_actions=lambda x: (x * .25 + .05).expand(2, dim))
    agent = LocalAgent(cfg, model, preprocessor=prep)
    planner = agent.planner
    planner.set_objective(lambda pred, act, keepdims=False: offset + pred.square().mean((0, 2)))
    with torch.no_grad():
        plan = planner.plan(torch.zeros(1))
    meta = planner.last_plan_meta
    passes = 2 if offset else 1
    width = 150 if task == "metaworld" else 300
    assert [a.shape[1] for a in batches] == ([width] * 5 + [8] * 12) * passes
    assert meta["did_restart"] == bool(offset)
    assert meta["total_candidates"] == passes * (5 * width + 96)
    assert meta["adam_steps_run"] == 10 * passes and meta["cem_iters"] == 5 * passes
    assert torch.isfinite(plan.actions).all()
    if task == "pusht":
        assert batches[0].abs().max() > 1
    else:
        assert all(a.min() >= -.2 and a.max() <= .3 for a in batches)
        assert not torch.equal(batches[0], batches[17])


def test_legacy_and_budget_controls():
    def cfg(*options):
        return resolve("pusht", "jepa-wm", *options)

    assert cfg()["planner"]["iterations"] == 30
    assert cfg("--planner", "original-cem", "--timing-four")["meta"]["eval_episodes"] == 4
    assert cfg("--planner", "fixed-hybrid")["optcem"]["hybrid"]["cem_samples"] == 150
    assert cfg("--planner", "adaptive", "--pusht-profile", "std80")["planner"]["var_scale"] == .8
    assert cfg("--planner", "icem", "--icem-profile", "balanced")["planner"]["num_samples"] == 240
    assert cfg("--planner", "grasp")["planner"]["planner_name"] == "grasp"
    assert cfg("--demo", "warm5")["planner"]["iterations"] == 5
    assert cfg("--selector", "costgrad")["token_eval"]["k"] == 128
    assert cfg("--planner", "cem-gd")["planner"]["num_samples"] == 3000
    assert cfg("--planner", "mppi")["planner"]["temperature"] == .5
    assert cfg("--planner", "gradcem")["planner"]["num_samples"] == 100
    assert cfg("--planner", "optcem-spectral")["optcem"]["spectral_frames"] == 5
    smoke = cfg("--planner", "spar", "--smoke")
    assert smoke["meta"]["eval_episodes"] == 1 and not smoke["meta"]["quick_debug"]
    for options in [("--planner", "spar", "--selector", "costgrad"),
                    ("--demo", "warm", "--selector", "full"), ("--hand-guidance",)]:
        with pytest.raises(SystemExit):
            cfg(*options)


def test_run_record(tmp_path):
    import json
    benchmark.record_run(tmp_path, argparse.Namespace(planner="spar"), [{"name": "example", "uuid": "private"}])
    data = json.loads((tmp_path / "run.json").read_text())
    assert data["options"]["planner"] == "spar"
    assert data["gpu_models"] == ["example"] and "private" not in str(data)


def test_full_comparison_matrix():
    import csv
    from paper import commands, verify

    with verify.CSV.open(encoding="utf-8", newline="") as src:
        rows = list(csv.DictReader(src))
    assert len(rows) == 72
    for row in rows:
        task, model, *args = commands.options(row, "original")
        cfg = resolve(task, model, *args)
        assert cfg["meta"]["eval_episodes"] == int(row["episodes"])
        guided = (cfg.get("hand_guidance") or cfg.get("optcem", {}).get("guidance")
                  or cfg.get("token_eval", {}).get("hand_guidance"))
        assert bool(guided) == (row["hand_guidance"] == "on")
