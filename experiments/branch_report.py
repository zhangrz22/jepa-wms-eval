"""Audit live decisions against frozen parameters and align them with their replay inputs."""
import argparse
import csv
import json
from pathlib import Path

import numpy as np

from audit_plans import compare, load_run
from branch_value import MODELS, PUSHT_METHOD, ROOT, SPLITS, calibrate, evaluate, original, outcome, read, save
from restart_gate import features, score


def audit_live(root, model, split, rows, frozen, differences=None):
    ref = PUSHT_METHOD[model]
    gate = frozen["rankers"][frozen["chosen"]]["gate"]
    limit = frozen["midpoint"]["limit"]
    folder = root / "live" / model / split
    manifest = root / "manifests" / f"pusht_{split}.json"
    live = load_run(folder, manifest, False)
    assert len(live) == len(rows) and {r["shard"] for r in live} == {f"{i}/4" for i in range(4)}
    for f in [*(folder / f"exit_{rank}" for rank in range(4)), folder.parent / "smoke/exit_3"]:
        assert f.read_text().strip() == "0"
    spec = rows[0]["spec"]
    assert live[0]["specs"] == {ref: spec, "calibrated": dict(spec, restart_gate=gate),
                                "guarded5": dict(spec, midpoint_limit=limit)}
    replay_changes = []
    for r, trial in zip(rows, live):
        for key in ("split", "model", "init_obs_sha256", "goal_obs_sha256", "manifest_sha256", "gpu", "torch"):
            assert r[key] == trial[key], (key, trial["ep_id"])
        assert trial["ep_id"] == r["episode"]["ep_id"]
        a, b, c = [trial["results"][k] for k in (ref, "calibrated", "guarded5")]
        # Compare the three timed arms exactly, even for an independent rerun.
        for key in ("iter0_min_cost", "cem_best_cost", "elite_handoff", "final_std_mean"):
            assert a[key] == b[key] == c[key], (model, split, trial["ep_id"], key)
        assert a["cem_best_cost"] == r["cem_best"]
        if differences is None:
            assert a["iter0_min_cost"] == r["first"], (model, split, trial["ep_id"], "iter0_min_cost")
        else:
            # Only the calibrated arm records the initial Adam cost.
            for field, probe, timed in (
                ("iter0_min_cost", r["first"], a["iter0_min_cost"]),
                ("adam_initial_cost", r["cuts"][0]["best"], b["adam_initial_cost"]),
                ("success", outcome(r, 10, original(r)), a["success"]),
                ("did_restart", original(r), a["did_restart"]),
            ):
                if probe != timed:
                    differences.append(dict(split=split, model=model, ep_id=trial["ep_id"],
                                            field=field, probe=probe, live=timed))
        for v in (a, b, c):
            assert v["cem_iters"] == r["rounds"] + 5 * v["did_restart"]
            early = v is c and c["midpoint_ratio"] < limit
            assert v["adam_steps_run"] == 10 * (1 + v["did_restart"]) - 5 * early
            n = spec["cem_samples"] * v["cem_iters"] + 96 * (1 + v["did_restart"]) - 40 * early
            assert v["total_candidates"] == n
            assert v["total_pred_steps"] == v["total_candidates"] * 6
        for v in (a, c):
            assert v["did_restart"] == (v["pre_restart_cost"] / max(v["iter0_min_cost"], 1e-6) > .45)
        if c["midpoint_ratio"] < limit:
            assert not c["did_restart"]
        values = features(*(b[k] for k in ("pre_restart_cost", "iter0_min_cost", "cem_best_cost",
                                           "adam_initial_cost", "before_check", "center_cost", "neighborhood")))
        np.testing.assert_allclose(values, b["gate_inputs"], atol=1e-12, rtol=0.)
        assert abs(b["gate_score"] - score(gate, values)) < 1e-12
        assert b["did_restart"] == (b["gate_score"] > gate["threshold"])
        if a["success"] != outcome(r, 10, original(r)):
            replay_changes.append(trial["ep_id"])
    arms = tuple(live[0]["specs"])
    pairs = [compare(live, a, b) for a in arms for b in arms if a != b]
    assert pairs == json.loads((folder / "pairs.json").read_text())
    return {name: live_stats(live, ref, name, replay_changes) for name in arms[1:]}


def live_stats(live, ref, name, replay_changes):
    m = compare(live, ref, name)
    no_switch, changed, changed_actions = [], [], []
    for row in live:
        a, b = row["results"][ref], row["results"][name]
        if (a["did_restart"], a["adam_steps_run"]) != (b["did_restart"], b["adam_steps_run"]):
            changed.append(row["ep_id"])
        else:
            if a["action_sha256"] != b["action_sha256"]:
                changed_actions.append(row["ep_id"])
            if a["success"] != b["success"]:
                no_switch.append(row["ep_id"])
    return dict(n=len(live), ref_success=m["ref_success"], success=m["success"], ci_pp=m["ci_pp"],
                gained=m["gained"], lost=m["lost"], ref_retries=sum(r["results"][ref]["did_restart"] for r in live),
                retries=m["restarts"], changed_compute=changed,
                early=sum(r["results"][name]["adam_steps_run"] < 10 for r in live),
                ref_sum_s=m["ref_sum_s"], sum_s=m["sum_s"], time_saved_pct=m["time_saved_pct"],
                speedup=m["speedup"], speed_ci=m["speed_ci"], ref_p50=m["ref_p50"], p50=m["p50"],
                ref_p95=m["ref_p95"], p95=m["p95"], main_changed_since_probe=replay_changes,
                identical_actions=m["identical_actions"], changed_actions_at_same_budget=changed_actions,
                label_flips_without_gate_change=no_switch)


def diagnose(rows, ratio_gate):
    # A retry changes the selected plan only when it decreases predicted cost.
    def group(part):
        changes = [r for r in part if r["retry_cost"] < r["cuts"][-1]["cost"]]
        diff = [outcome(r, 10, True) - outcome(r, 10, False) for r in changes]
        return dict(n=len(part), lower_cost=len(changes), gains=diff.count(1), losses=diff.count(-1))

    def selected(r, t):
        cut = r["cuts"][t]
        if original(r, t) and r["retry_cost"] < cut["cost"]:
            return r["retry_action"]
        return cut["action"]

    def calibrated(r):
        c = r["cuts"][-1]
        x = features(c["cost"], r["first"], r["cem_best"], r["cuts"][0]["best"],
                     c["best"], c["center"], c["neighborhood"])
        return score(ratio_gate, x) > ratio_gate["threshold"]

    return dict(triggered=group([r for r in rows if original(r)]),
                skipped=group([r for r in rows if not original(r)]),
                unique_actions=sum(len(r["outcomes"]) for r in rows),
                calibrated_ratio_flips=sum(original(r) != calibrated(r) for r in rows),
                step9_changed_actions=sum(selected(r, 9) != selected(r, 10) for r in rows),
                step9_changed_retries=sum(original(r, 9) != original(r) for r in rows),
                retry_p50_s=float(np.median([r["retry_s"] for r in rows])))


def report(root, out, replay_only=False, verify_archive=False):
    if not __debug__:
        raise RuntimeError("Audit requires Python assertions")
    differences = [] if verify_archive else None
    out.mkdir(exist_ok=True, parents=True)
    by_split = {}
    for split in SPLITS:
        runs = {m: read(root, m, split) for m in MODELS}
        for a, b in zip(*runs.values()):
            for key in ("episode", "init_obs_sha256", "goal_obs_sha256"):
                assert a[key] == b[key], (key, split, a["episode"]["ep_id"])
        if split == "train185":
            old = ROOT / "results/2026-12-14/evidence/stress/train_inputs.jsonl"
            archived = [json.loads(s) for s in old.read_text().splitlines()]
            assert len(archived) == len(runs[MODELS[0]])
            for a, b in zip(archived, runs[MODELS[0]]):
                for key in ("init_obs_sha256", "goal_obs_sha256"):
                    assert a[key] == b[key]
            rules = calibrate(runs[MODELS[0]] + runs[MODELS[1]])
            frozen = json.loads((root / "gates.json").read_text())
            assert frozen["chosen"] == rules["chosen"]
            assert frozen["midpoint"] == rules["midpoint"]
            for name, item in rules["rankers"].items():
                other = frozen["rankers"][name]
                for key in ("retries", "oof_delta", "oof_retries"):
                    assert item[key] == other[key]
                for key, v in item["gate"].items():
                    np.testing.assert_allclose(v, other["gate"][key], atol=1e-10, rtol=0.)
        by_split[split] = {}
        for m, rows in runs.items():
            study = evaluate(rows, frozen)
            study["retry_effects"] = diagnose(rows, frozen["rankers"]["ratio"]["gate"])
            if split != "train185" and not replay_only:
                study["live"] = audit_live(root, m, split, rows, frozen, differences)
            by_split[split][m] = study
    if verify_archive:
        expected = json.loads((root / "cross_run_differences.json").read_text())
        if differences != expected:
            raise ValueError(f"Cross-run discrepancies differ from the archive: {differences}")
    save(out / "summary.json", by_split)
    with (out / "replay.csv").open("w", newline="") as f:
        writer = csv.writer(f, lineterminator="\n")
        writer.writerow(["split", "model", "policy", "n", "success", "gains", "losses", "retries",
                         "first_updates", "estimated_s", "estimated_saved_pct", "ci_low_pp", "ci_high_pp"])
        for split, runs in by_split.items():
            for model, run in runs.items():
                for name, v in run["policies"].items():
                    writer.writerow([split, model, name, run["n"], v["success"], len(v["gained"]), len(v["lost"]),
                                     v["retries"], v["updates"], round(v["estimate_s"], 4),
                                     round(v["saved_pct"], 4), *[round(x, 4) for x in v["ci_pp"]]])


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("--out", type=Path, required=True)
    mode = p.add_mutually_exclusive_group()
    mode.add_argument("--replay-only", action="store_true", help="Audit shared-prefix evidence without timing runs")
    mode.add_argument("--verify-archive", action="store_true",
                      help="Require the exact archived cross-run discrepancies and verify within-run timing")
    args = p.parse_args()
    report(args.root, args.out, args.replay_only, args.verify_archive)
