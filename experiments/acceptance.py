"""Recompute the four model/task comparisons from shard logs, without CUDA."""
import argparse
import csv
import json
from pathlib import Path
from statistics import median

from audit_plans import compare, load_run
from branch_study import REFERENCES, SPLITS, save, shortlist

COMMON = ("spectral96", "spectral150", "spectral300", "no_restart")
CONTROLS = (("quick150", "spectral150"), ("no_adam", "adam_only"),
            ("adam_only", "no_restart"), ("no_restart", "spectral150"),
            ("no_gate", "spectral150"), ("spectral150", "spectral96"),
            ("spectral150", "spectral300"), ("quick3", "spectral300"),
            ("wide_no_adam", "wide_adam_only"), ("wide_adam_only", "wide_no_restart"),
            ("wide_no_restart", "spectral300"), ("wide_no_gate", "spectral300"),
            ("spectral300", "taper"), ("grad1", "grad1024"),
            ("no_restart", "damp_spectral"), ("quick150", "damp_iid"),
            ("damp_spectral", "guide_spectral"), ("no_restart", "guide_spectral"))


def verdict(m):
    if m["success"] < m["ref_success"]:
        return "fewer_successes"
    if m["ci_pp"][0] <= -3:
        return "inconclusive"
    return "pass" if m["speedup"] >= 1.5 else "too_slow"


def rank(groups, candidates):
    """Rank by worst paired speedup over all required lists."""
    entries = []
    for arm in candidates:
        scores = [g["versus_base"][arm] for g in groups]
        entries.append(dict(arm=arm, passed=sum(m["verdict"] == "pass" for m in scores),
                            required=len(scores), worst_speedup=min(m["speedup"] for m in scores)))
    entries.sort(key=lambda e: e["worst_speedup"], reverse=True)
    return dict(order=entries, winner=next((e["arm"] for e in entries if e["passed"] == e["required"]), None))


def audit(root, split, model):
    mw = split.startswith("mw_")
    bank = split if mw else f"pusht_{split}"
    folder = root / split
    manifest = root / "manifests" / f"{bank}.json"
    rows = load_run(folder, manifest, False)
    assert len(rows) == (48 if mw else {"dev21": 21, "train185": 185}.get(split, 96))
    n = int(rows[0]["shard"].split("/")[1])
    for i in range(n):
        assert (folder / f"exit_{i}").read_text().strip() == "0"
    if split in ("main96", "train185"):
        path = root / ("inputs.jsonl" if split == "main96" else "train_inputs.jsonl")
        saved = [json.loads(line) for line in path.read_text().splitlines()]
        assert len(rows) == len(saved)
        for r, original in zip(rows, saved):
            assert all(r[k] == original[k] for k in ("ep_id", "init_obs_sha256", "goal_obs_sha256"))
    if mw:
        assert len({r["ep_seed"] for r in rows}) == len(rows)
    for r in rows:
        assert r["model"] == model and r["split"] == split
        assert int(r["shard"].split("/")[1]) == n
        if not mw:
            results = r["results"]
            for prefix, full in (("", "spectral150"), ("wide_", "spectral300")):
                if full not in results:
                    continue
                for variant in ("no_adam", "adam_only", "no_restart"):
                    if prefix+variant in results:
                        for k in ("iter0_min_cost", "cem_best_cost"):
                            assert results[prefix+variant][k] == results[full][k], (r["ep_id"], variant, k)
            if "taper" in results and "spectral300" in results:
                assert results["taper"]["iter0_min_cost"] == results["spectral300"]["iter0_min_cost"]
        for name, result in r["results"].items():
            spec = r["specs"][name]
            assert len(result["action_sha256"]) == 64
            if name == "base":
                assert spec["dtype"] == "bf16" and spec["use_sdpa"]
                assert result["total_candidates"] == (7 * 15 * 300 if mw else 30 * 300)
            if mw:
                steps = result["replans"]
                assert [v["plan_length"] for v in steps] == [6, 6, 6, 6, 6, 5, 2]
                assert result["num_replans"] == len(steps) == 7
                assert not result["success"] or result["any_step_success"]
                if spec.get("damp_reach"):
                    if name == "guide_spectral":
                        assert spec == dict(r["specs"]["damp_spectral"], goal_feedback=True)
                        assert steps[0]["hand_distance"] == r["results"]["damp_spectral"]["replans"][0]["hand_distance"]
                    else:
                        parent = {"damp_spectral": "no_restart", "damp_iid": "quick150"}[name]
                        assert spec == dict(r["specs"][parent], damp_reach=True)
                    initial = steps[0]["hand_distance"]
                    for v in steps:
                        d = v["hand_distance"]
                        assert d >= 0
                        expected = min(1., 2*d/initial) if initial else float(d > 0)
                        assert v["translation_gain"] == expected
                # The renderer consumes a zero-action frame during reset_warmup.
                assert steps[0]["elapsed_steps"] == 1
                assert result["total_env_steps"] == sum(v["steps_executed"] for v in steps) == 99
                assert result["act_time_s"] == sum(v["act_time_s"] for v in steps)
                assert result["total_candidates"] == sum(v["total_candidates"] for v in steps)
                assert result["total_pred_steps"] == sum(v["total_pred_steps"] for v in steps)
                for j, v in enumerate(steps):
                    assert v["replan_seed"] == (r["plan_seed"] + j * 10007) % (2**32-2)
                    if "cem_spectral_frames" in spec:
                        assert v["spectral_steps"] == 5 * v["plan_length"]
            elif "cem_spectral_frames" in spec:
                assert result["spectral_steps"] == 30
                assert result["total_pred_steps"] == 6 * result["total_candidates"]
            if name in ("no_restart", "wide_no_restart", "damp_spectral", "guide_spectral"):
                assert not any(v["did_restart"] for v in (result["replans"] if mw else [result]))
    return rows


def metrics(rows):
    names = list(rows[0]["specs"])
    versus = {}
    for arm in names:
        m = compare(rows, "base", arm)
        m.update(verdict=verdict(m) if arm != "base" else "reference",
                 batch_speedup=m["ref_sum_s"] / m["sum_s"])
        versus[arm] = m
        if "replans" in rows[0]["results"][arm]:
            steps = [v for row in rows for v in row["results"][arm]["replans"]]
            m.update(calls=len(steps), restart_calls=sum(v["did_restart"] for v in steps),
                     reached_then_lost=m["any_success"]-m["success"])
            if rows[0]["specs"][arm].get("damp_reach"):
                gains = [v["translation_gain"] for v in steps]
                m.update(damped_calls=sum(g < 1 for g in gains), median_gain=median(gains))
    pairs = [compare(rows, a, b) for a, b in CONTROLS if a in names and b in names]
    return dict(n=len(rows), gpu=rows[0]["gpu"], model=rows[0]["model"], split=rows[0]["split"],
                manifest_sha256=rows[0]["manifest_sha256"], torch=rows[0]["torch"],
                versus_base=versus, controls=pairs)


def verify_repeat(first, second):
    """Check that the ablations replayed the same tasks as the main study."""
    assert len(first) == len(second)
    for a, b in zip(first, second):
        start = "init_state_sha256" if a["split"].startswith("mw_") else "init_obs_sha256"
        for key in ("ep_id", "model", "manifest_sha256", start, "goal_obs_sha256",
                    "plan_seed", "ep_seed", "gpu", "torch"):
            assert a[key] == b[key], (key, a["ep_id"])
    summary = {}
    for arm in sorted(first[0]["specs"].keys() & second[0]["specs"].keys()):
        assert first[0]["specs"][arm] == second[0]["specs"][arm]
        summary[arm] = {k: [a["ep_id"] for a, b in zip(first, second)
                            if a["results"][arm][k] != b["results"][arm][k]]
                        for k in ("action_sha256", "success")}
    return summary


def compare_reach_repeats(first, second):
    """Keep same-run pairs intact. Only compare repeats on identical rendered goals."""
    assert len(first) == len(second) == 48
    same, changed = [], []
    for a, b in zip(first, second):
        for key in ("ep_id", "ep_seed", "plan_seed", "task", "split", "manifest_sha256",
                    "init_state_sha256", "expert_success", "expert_reward", "torch", "gpu", "model"):
            assert a[key] == b[key], (key, a["ep_id"])
        if a["goal_obs_sha256"] != b["goal_obs_sha256"]:
            changed.append(dict(ep_id=a["ep_id"], first=a["goal_obs_sha256"], second=b["goal_obs_sha256"]))
        else:
            same.append((a, b))
    assert same
    left, right = zip(*same)
    audit = dict(total=len(first), matched=len(same), different_goals=changed)
    if changed:
        print("Different rendered goals", first[0]["split"], [x["ep_id"] for x in changed])
        audit["same_goal_only"] = {
            key: {arm: {k: m[k] for k in ("ref_success", "success", "n", "ci_pp", "speedup", "verdict")}
                  for arm, m in metrics(rows)["versus_base"].items()}
            for key, rows in (("original", left), ("supplement", right))}
    return verify_repeat(left, right), audit


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for option in ("primary", "ablation", "transfer", "out"):
        p.add_argument("--" + option, type=Path, required=True)
    p.add_argument("--amd", type=Path)
    p.add_argument("--wide", type=Path)
    p.add_argument("--grad", type=Path)
    p.add_argument("--stress", type=Path)
    p.add_argument("--damping", type=Path)
    p.add_argument("--feedback", type=Path)
    p.add_argument("--decisions", type=Path, help="Include the independently audited budget experiments in the dashboard")
    p.add_argument("--partial", action="store_true", help="List incomplete groups without declaring a winner")
    args = p.parse_args()
    if not __debug__:
        raise RuntimeError("Run with Python assertions enabled")
    groups, runs, pending = {}, {}, []
    def add(key, root, split, model="dino-wm"):
        if args.partial and not (root / split / "pairs.json").exists():
            pending.append(key)
            return
        rows = audit(root, split, model)
        groups[key] = metrics(rows)
        runs[key] = rows

    for split in ("dev21", *SPLITS):
        add("primary/" + split, args.primary, split)
        add("ablation/" + split, args.ablation, split)
        if args.amd:
            add("amd/" + split, args.amd, split)
        if args.wide and split in SPLITS:
            add("wide/" + split, args.wide, split)
        if args.grad and split in SPLITS:
            key = "grad/" + split
            add(key, args.grad, split)
            if key in runs:
                for r in runs[key]:
                    a, b = [r["results"][k] for k in ("grad1", "grad1024")]
                    assert all(a[k] == b[k] for k in ("cem_best_cost", "adam_initial_cost"))
                    assert dict(r["specs"]["grad1"], adam_loss_scale=1024) == r["specs"]["grad1024"]
                groups[key]["diagnostics"] = {
                    arm: {k: median(r["results"][arm][k] for r in runs[key]) for k in
                          ("first_grad_norm", "first_grad_zero_frac", "adam_initial_cost", "final_min_cost")}
                    for arm in ("grad1", "grad1024")}
    add("pusht_jepa", args.transfer / "pusht_jepa", SPLITS[0], "jepa-wm")
    add("reach", args.transfer / "reach", "mw_reach_ep48")
    add("wall", args.transfer / "wall", "mw_reach_wall_ep48", "jepa-wm")
    if args.stress:
        add("train185", args.stress, "train185")
        if "train185" in runs:
            fresh = [r for r in runs["train185"] if not r["seen_origin"]]
            assert len(fresh) == 18
            groups["subset18"] = metrics(fresh)
    output = dict(groups=groups, pending=pending, repeat={}, reach_replay={})
    for experiment in ("damping", "feedback"):
        root = getattr(args, experiment)
        if not root:
            continue
        for task, split, model in (("reach", "mw_reach_ep48", "dino-wm"),
                                   ("wall", "mw_reach_wall_ep48", "jepa-wm")):
            k = experiment + "/" + task
            add(k, root / task, split, model)
            if k in runs and task in runs:
                output["repeat"][k], output["reach_replay"][k] = compare_reach_repeats(runs[task], runs[k])
    for split in ("dev21", *SPLITS):
        x, y = "primary/" + split, "ablation/" + split
        if x in runs and split in SPLITS:
            groups[x]["references"] = [compare(runs[x], ref, arm)
                                       for arm in ("spectral150", "spectral300")
                                       for ref in REFERENCES]
        if x in runs and y in runs:
            output["repeat"][split] = verify_repeat(runs[x], runs[y])
        if y in runs and "wide/" + split in runs:
            output["repeat"]["wide/" + split] = verify_repeat(runs[y], runs["wide/" + split])
    if all("primary/" + split in runs for split in SPLITS):
        by_split = {}
        for split in SPLITS:
            rows = runs["primary/" + split]
            arms = tuple(rows[0]["specs"])
            by_split[split] = [compare(rows, a, b) for a in arms for b in arms if a != b]
        output["branch_selection"] = shortlist(by_split)
        if (args.primary / "selection.json").exists():
            assert output["branch_selection"] == json.loads((args.primary / "selection.json").read_text())

    required = ["ablation/" + s for s in SPLITS] + ["pusht_jepa", "reach", "wall"]
    if all(k in runs for k in required):
        for k in required:
            assert runs[k][0]["gpu"].endswith("5090")
            for arm in COMMON:
                assert runs[k][0]["specs"][arm] == runs[required[0]][0]["specs"][arm]
        output["four_groups"] = rank([groups[k] for k in required], COMMON)
        output["local"] = {k: rank([groups[k]], COMMON) for k in required[2:]}
        output["local"]["pusht_dino"] = rank([groups[k] for k in required[:2]], COMMON)
        # Preserve the fixed search ranking. A later controller is an opt-in
        # recommendation only where none of those candidates passed.
        recommendations = {}
        for task, decision in output["local"].items():
            arm = decision["winner"]
            sources = required[:2] if task == "pusht_dino" else [task]
            follow = "feedback/" + task
            if not arm and follow in groups and groups[follow]["versus_base"]["guide_spectral"]["verdict"] == "pass":
                arm, sources = "guide_spectral", [follow]
            recommendations[task] = dict(arm=arm or "base", groups=sources,
                                         exploratory=arm == "guide_spectral")
        output["recommendations"] = recommendations
    args.out.mkdir(parents=True, exist_ok=True)
    save(args.out / "acceptance.json", output)
    with (args.out / "summary.csv").open("w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(("group arm success n ref_success delta_pp lo_pp hi_pp p50 p95 speedup batch_speedup "
                         "peak_gb mean_candidates verdict ref_p50 ref_p95 ref_peak_gb speed_lo speed_hi "
                         "gained lost any_success calls restart_calls damped_calls").split())
        for k, g in groups.items():
            for a, m in g["versus_base"].items():
                writer.writerow([k, a, m["success"], m["n"], m["ref_success"], m["delta_pp"], *m["ci_pp"],
                                 m["p50"], m["p95"], m["speedup"], m["batch_speedup"], m["peak_gb"],
                                 m["mean_candidates"], m["verdict"], m["ref_p50"], m["ref_p95"], m["ref_peak_gb"],
                                 *m["speed_ci"], len(m["gained"]), len(m["lost"]), m.get("any_success"),
                                 m.get("calls"), m.get("restart_calls", m.get("restarts")), m.get("damped_calls")])
    with (args.out / "episodes.csv").open("w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow("group ep_id traj_id offset ep_seed plan_seed arm base_success success base_s time_s ratio candidates state_dist pos_diff angle_diff_deg action_sha256".split())
        for k, rows in runs.items():
            for row in rows:
                b = row["results"]["base"]
                for a, r in row["results"].items():
                    writer.writerow([k, row["ep_id"], row.get("traj_id"), row.get("offset"), row["ep_seed"],
                                     row["plan_seed"], a, int(b["success"]), int(r["success"]), b["act_time_s"],
                                     r["act_time_s"], b["act_time_s"]/r["act_time_s"], r["total_candidates"],
                                     r["state_dist"], r.get("pos_diff"), r.get("angle_diff_deg"), r["action_sha256"]])
    template = (Path(__file__).resolve().parents[1] / "docs/acceptance.html").read_text()
    compact = {key: [[row["ep_id"], row.get("traj_id"), row.get("offset"),
                      {a: [int(r["success"]), r["act_time_s"], r["state_dist"], r["total_candidates"]]
                       for a, r in row["results"].items()}] for row in rows] for key, rows in runs.items()}
    if "subset18" in groups:
        compact["subset18"] = [s for s, r in zip(compact["train185"], runs["train185"]) if not r["seen_origin"]]
    dashboard = dict(output, episodes=compact)
    if args.decisions:
        dashboard["decisions"] = json.loads(args.decisions.read_text())
    data = json.dumps(dashboard, separators=(",", ":"), allow_nan=False)
    (args.out / "index.html").write_text(template.replace("/*DATA*/null", data.replace("<", "\\u003c")))
    print("Audited", len(groups), "groups. Pending:", pending)
    if "four_groups" in output:
        print(json.dumps(output["four_groups"], indent=2))


if __name__ == "__main__":
    main()
