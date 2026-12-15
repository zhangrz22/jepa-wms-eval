"""Verify the frozen nine-update test against both independent ten-update controls."""
import argparse
from collections import Counter
import json
from pathlib import Path

import numpy as np

from audit_plans import compare, load_run
from branch_replay import ROOT, PUSHT_METHOD, fresh_windows, save


def savings(a, b, groups):
    """Paired ratio of sums, resampled by source trajectory."""
    _, index = np.unique(groups, return_inverse=True)
    n = len(np.unique(groups))
    samples = np.random.default_rng(0).integers(n, size=(10000, n))
    def total(values):
        return np.bincount(index, weights=values)[samples].sum(axis=1)
    ci = np.percentile(100 * (1 - total(b) / total(a)), [2.5, 97.5])
    return dict(ref_s=float(a.sum()), other_s=float(b.sum()),
                saved_pct=float(100 * (1 - b.sum() / a.sum())), ci_pct=ci.tolist())


def audit(root, model):
    path = root / "cut9" / model / "cut42"
    manifest = root / "manifests/pusht_cut42.json"
    assert json.loads(manifest.read_text()) == fresh_windows(manifest.parent, "cut42")
    rows = load_run(path, manifest, False)
    assert len(rows) == 42 and {r["shard"] for r in rows} == {"0/1"}
    assert all(f.read_text().strip() == "0" for f in (path / "exit_0", path.parent / "smoke/exit_3"))
    orders = Counter(tuple(r["order"]) for r in rows)
    assert len(orders) == 6 and set(orders.values()) == {7}
    ref = PUSHT_METHOD[model]
    spec = json.loads((ROOT / "experiments/configs" / f"{ref}.json").read_text())
    assert rows[0]["specs"] == {ref: spec, "repeat": spec, "cut9": dict(spec, adam_cut=9)}
    for r in rows:
        assert r["model"] == model and r["split"] == "cut42"
        for arm, x in r["results"].items():
            assert x["act_time_s"] > 0
            assert x["success"] == (x["pos_diff"] < 20 and x["angle_diff_deg"] < 20)
            assert x["did_restart"] == (x["pre_restart_cost"] / max(1e-6, x["iter0_min_cost"]) > .45)
            passes = 1 + x["did_restart"]
            steps = 10 * passes - (arm == "cut9")
            assert x["adam_steps_run"] == steps
            assert x["total_candidates"] == spec["cem_samples"] * x["cem_iters"] + 16 * passes + 8 * steps
            assert x["total_pred_steps"] == 6 * x["total_candidates"]
    arms = tuple(rows[0]["specs"])
    pairs = [compare(rows, a, b) for a in arms for b in arms if a != b]
    assert pairs == json.loads((path / "pairs.json").read_text())
    groups = [r["traj_id"] for r in rows]
    assert len(set(groups)) == 21 and set(Counter(groups).values()) == {2}
    a, b, c = [np.array([r["results"][k]["act_time_s"] for r in rows]) for k in (ref, "repeat", "cut9")]
    stats = dict(n=len(rows), against_mean=savings((a+b)/2, c, groups),
                 repeat_control=savings(a, b, groups), comparisons=[])
    for pair in pairs:
        left, right = pair["ref"], pair["arm"]
        if right == ref or left == "cut9":
            continue
        flips = [r["ep_id"] for r in rows if r["results"][left]["did_restart"] !=
                 r["results"][right]["did_restart"]]
        stats["comparisons"].append(dict(pair, changed_retries=flips))
    return stats, [(r["init_obs_sha256"], r["goal_obs_sha256"]) for r in rows]


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    report, hashes = {}, []
    for model in PUSHT_METHOD:
        report[model], obs = audit(args.root, model)
        hashes.append(obs)
    assert hashes[0] == hashes[1]
    args.out.mkdir(exist_ok=True, parents=True)
    save(args.out / "cut9.json", report)
