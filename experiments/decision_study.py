"""Rebuild the decision and iCEM figures from completed paired runs, without CUDA."""
import argparse
import json
from pathlib import Path
from statistics import median

from acceptance import verify_repeat
from audit_plans import compare, load_run
from main_method import MW_TASKS, resolve_arms

ROOT = Path(__file__).resolve().parents[1]
REF = "spectral300"
TEST = "val96_seed1_r8"
ARMS = (REF, "adaptive_handoff", "adaptive_refine", "adaptive_both", "selective_restart")
TASKS = {"dino": ("dino-wm", TEST), "jepa": ("jepa-wm", TEST),
         "reach": ("dino-wm", "mw_reach_ep48"), "wall": ("jepa-wm", "mw_reach_wall_ep48")}
FOLLOW = dict(TASKS, dino_b=("dino-wm", "main96"))


def read(folder, split, model="dino-wm"):
    mw = split in MW_TASKS
    manifest = split if mw else f"pusht_{split}"
    rows = load_run(folder / split, folder / "manifests" / f"{manifest}.json", False)
    assert len(rows) == (48 if mw else 21 if split == "dev21" else 96)
    assert {row["shard"] for row in rows} == {f"{i}/4" for i in range(4)}
    for rank in range(4):
        assert (folder / split / f"exit_{rank}").read_text().strip() == "0"
    assert all(r["split"] == split and r["model"] == model for r in rows)
    arms = rows[0]["specs"]
    pairs = [compare(rows, a, b) for a in arms for b in arms if a != b]
    assert pairs == json.loads((folder / split / "pairs.json").read_text()), (folder, split)
    return rows


def primary(a):
    return a["cem_iters"] - 5 * int(a["did_restart"])


def updates(a):
    return a["adam_steps_run"] - 10 * int(a["did_restart"])


def verify(rows, prior, split):
    specs = rows[0]["specs"]
    expected = ARMS if split == "dev21" else ("base", *ARMS)
    assert tuple(specs) == expected
    wide = json.loads((ROOT / "experiments/configs/spectral300.json").read_text())
    target = wide["restart_plateau_ratio"]
    early = dict(wide, handoff_best_ratio=target, handoff_elite_ratio=target ** .5)
    plateau = dict(adam_early_stop=True, adam_min_steps=4, adam_rel_tol=.01,
                   adam_patience=2, adam_target_ratio=target)
    assert specs[REF] == wide == prior[0]["specs"][REF]
    assert specs["adaptive_handoff"] == early
    assert specs["adaptive_refine"] == dict(wide, **plateau)
    assert specs["adaptive_both"] == dict(early, **plateau)
    assert specs["selective_restart"] == dict(wide, restart_plateau_ratio=target ** .5)
    for row, previous in zip(rows, prior):
        for key in ("ep_id", "init_obs_sha256", "goal_obs_sha256", "plan_seed", "ep_seed"):
            assert row[key] == previous[key], (row["ep_id"], key)
        r = row["results"]
        if "base" in r:
            assert specs["base"]["dtype"] == "bf16" and specs["base"]["use_sdpa"]
            # Full CEM also unrolls the mean once per iteration, outside the sampled population.
            assert not specs["base"]["skip_mean_unroll"] and r["base"]["iters_run"] == 30
            assert r["base"]["total_candidates"] == 9000 and r["base"]["total_pred_steps"] == (9000 + 30) * 6
        for name in ARMS:
            a = r[name]
            assert a["iter0_min_cost"] == r[REF]["iter0_min_cost"] > 0
            assert 2 <= primary(a) <= 14
            assert 5 <= updates(a) <= 10
            if not specs[name]["adam_early_stop"]:
                assert updates(a) == 10
            ratio = a["pre_restart_cost"] / max(a["iter0_min_cost"], 1e-6)
            assert a["did_restart"] == (ratio > specs[name]["restart_plateau_ratio"])
            assert a["final_min_cost"] <= a["pre_restart_cost"]
            count = 300 * a["cem_iters"] + 8 * a["adam_steps_run"] + 16 * (1 + a["did_restart"])
            assert count == a["total_candidates"] and 6 * count == a["total_pred_steps"]
        for a, b in ((REF, "adaptive_refine"), (REF, "selective_restart"),
                     ("adaptive_handoff", "adaptive_both")):
            assert primary(r[a]) == primary(r[b]) and r[a]["cem_best_cost"] == r[b]["cem_best_cost"]


def describe(rows, ref, arm):
    m = compare(rows, ref, arm)
    fields = ("n", "clusters", "success", "ref_success", "p50", "p95", "sum_s", "speedup", "speed_ci",
              "ci_pp", "delta_pp", "time_saved_pct", "mean_candidates", "peak_gb", "lost", "gained", "faster",
              "identical_actions", "pred_step_ratio")
    out = {k: m[k] for k in fields}
    if arm in ARMS:
        runs = [r["results"][arm] for r in rows]
        out.update(restarts=sum(a["did_restart"] for a in runs),
                   early=sum(a["elite_handoff"] for a in runs),
                   rounds=sum(map(primary, runs)), updates=sum(map(updates, runs)),
                   stopped=sum(updates(a) < 10 for a in runs))
    return out


def study(root, icem, split):
    assert (root / split / "queue.exit").read_text().strip() == "0"
    rows, prior = read(root, split), read(icem, split)
    verify(rows, prior, split)
    d = dict(main={a: describe(rows, REF, a) for a in ARMS},
             icem={a: describe(prior, REF, a) for a in prior[0]["specs"]},
             vs_icem=describe(prior, "icem_ref", REF))
    if split == TEST:
        d["base"] = {a: describe(rows, "base", a) for a in ("base", *ARMS)}
    # Count changes on the episodes where the primary search or restart decision actually changed.
    for name in ARMS[1:]:
        paired = [(r["results"][REF], r["results"][name]) for r in rows]
        if name == "selective_restart":
            changed = [(x, y) for x, y in paired if x["did_restart"] != y["did_restart"]]
        else:
            changed = [(x, y) for x, y in paired if primary(x) != primary(y) or updates(x) != updates(y)]
        d["main"][name].update(changed=len(changed),
                               changed_wins=sum(y["success"] and not x["success"] for x, y in changed),
                               changed_losses=sum(x["success"] and not y["success"] for x, y in changed))
    return d


def decisions(row, name):
    a = row["results"][name]
    return a["replans"] if "replans" in a else [a]


def transfer(folder, model, split, remaining=False):
    assert (folder / "queue.exit").read_text().strip() == "0"
    rows = read(folder, split, model)
    ref = resolve_arms(["main"], model, split)[0]
    mw = split in MW_TASKS
    specs = rows[0]["specs"]
    main = json.loads((ROOT / "experiments/configs" / f"{ref}.json").read_text())
    assert specs[ref] == main
    if remaining:
        assert list(specs) == [ref, "remaining_refine"]
        assert specs["remaining_refine"] == dict(main, adam_remaining=True)
    else:
        assert list(specs) == [ref, "record_refine", "progress"]
        assert specs["record_refine"] == dict(main, adam_record_patience=3)
        assert specs["progress"] == dict(main, adam_record_patience=3, cem_record_patience=2,
                                         median_restart=not mw, restart_plateau_ratio=0.,
                                         handoff_elite_ratio=None, handoff_std=None, handoff_rel_imp=None)
    for row in rows:
        for name in specs:
            trial = row["results"][name]
            plans = decisions(row, name)
            if mw:
                assert [v["plan_length"] for v in plans] == [6, 6, 6, 6, 6, 5, 2]
                assert [v["replan_seed"] for v in plans] == [v["replan_seed"] for v in decisions(row, ref)]
                assert all(not v["did_restart"] for v in plans)
                assert trial["act_time_s"] == sum(v["act_time_s"] for v in plans)
            else:
                assert trial["iter0_min_cost"] == row["results"][ref]["iter0_min_cost"]
                if name == "progress":
                    best, mid = trial["iter0_min_cost"], trial["initial_median"]
                    assert 0 < best <= mid and trial["restart_target"] == best / mid
                    assert trial["did_restart"] == (trial["pre_restart_cost"] / best > best / mid)
                else:
                    ratio = trial["pre_restart_cost"] / max(trial["iter0_min_cost"], 1e-6)
                    assert trial["did_restart"] == (ratio > main["restart_plateau_ratio"])
            for v in plans:
                assert 2 <= primary(v) <= 14 and 3 <= updates(v) <= 10
                assert name != ref or updates(v) == 10
                if name == "remaining_refine":
                    t, last = updates(v), v["adam_last_gain"]
                    assert 0 <= last < t
                    if t < 10:
                        assert last >= 1 and t == (10 + last + 1) // 2
                n = main["cem_samples"] * v["cem_iters"] + 8 * v["adam_steps_run"] + 16 * (1 + v["did_restart"])
                assert n == v["total_candidates"] and n * v.get("plan_length", 6) == v["total_pred_steps"]
            assert sum(v["total_candidates"] for v in plans) == trial["total_candidates"]
            assert sum(v["total_pred_steps"] for v in plans) == trial["total_pred_steps"]
        # Later closed-loop calls can start from different states.
        refined = "remaining_refine" if remaining else "record_refine"
        assert primary(decisions(row, ref)[0]) == primary(decisions(row, refined)[0])
    out = {}
    for name in specs:
        stats = describe(rows, ref, name)
        calls = [v for r in rows for v in decisions(r, name)]
        stats.update(calls=len(calls), rounds=sum(map(primary, calls)), updates=sum(map(updates, calls)),
                     stopped=sum(updates(v) < 10 for v in calls), restarts=sum(v["did_restart"] for v in calls))
        if mw:
            stats["ever_success"] = sum(r["results"][name]["any_step_success"] for r in rows)
        if name in ("record_refine", "remaining_refine"):
            # A closed-loop episode may have multiple calls. Condition on actual
            # early exits for diagnosis only, never for primary effect estimates.
            untouched = [r for r in rows if all(updates(v) == 10 for v in decisions(r, name))]
            stats["no_exit"] = dict(n=len(untouched), ref_success=sum(r["results"][ref]["success"] for r in untouched),
                                    success=sum(r["results"][name]["success"] for r in untouched),
                                    flips=[r["ep_id"] for r in untouched
                                           if r["results"][name]["success"] != r["results"][ref]["success"]])
        if name == "remaining_refine":
            stats["update_counts"] = [sum(updates(v) == t for v in calls) for t in range(6, 11)]
            assert sum(stats["update_counts"]) == len(calls)
        if not mw and name == "progress":
            ratios = [v["restart_target"] for v in calls]
            stats["target_range"] = [min(ratios), median(ratios), max(ratios)]
        out["main" if name == ref else name] = stats
    return out


def rerun(root, key, model, split):
    """Compare repeated references only on matched inputs, never pool trials."""
    first, second = [read(root / stage / key, split, model) for stage in ("progress", "remaining")]
    same = []
    changed = []
    for a, b in zip(first, second):
        assert a["ep_id"] == b["ep_id"]
        if a["goal_obs_sha256"] != b["goal_obs_sha256"]:
            changed.append(a["ep_id"])
        else:
            same.append((a, b))
    assert same
    ref = resolve_arms(["main"], model, split)[0]
    flips = verify_repeat(*zip(*same))[ref]
    return dict(matched=len(same), different_goals=changed, changed_success=flips["success"],
                changed_actions=len(flips["action_sha256"]))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path, help="directory with iCEM, adaptive/ and progress/ records")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    results = {s: study(args.root / "adaptive", args.root, s) for s in ("dev21", TEST)}
    results["transfer"] = {key: transfer(args.root / "progress" / key, *task) for key, task in TASKS.items()}
    results["remaining"] = {key: transfer(args.root / "remaining" / key, *task, remaining=True)
                            for key, task in FOLLOW.items()}
    results["rerun"] = {key: rerun(args.root, key, *task) for key, task in TASKS.items()}
    args.out.write_text(json.dumps(results, indent=2, allow_nan=False) + "\n")
