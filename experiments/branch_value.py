"""Audit shared-prefix replay and calibrate a single Push-T restart gate on train185."""
import argparse
import json
from pathlib import Path

import numpy as np

from branch_replay import A, ROOT, SPLITS, digest, fresh_windows, PUSHT_METHOD, save
from restart_gate import features, score

MODELS = tuple(PUSHT_METHOD)
RANKERS = ("ratio", "risk", "value")


def verify_trace(row):
    cuts, outcomes = row["cuts"], row["outcomes"]
    assert len(cuts) == 11 and 2 <= row["rounds"] <= 14
    assert 0 < row["first"] <= min(row["median"], row["initial_mean"])
    assert row["cem_best"] <= row["first"]
    assert 0 < row["retry_s"] < row["forced_s"] - cuts[0]["tail_s"]
    assert cuts[-1]["tail_s"] == 0 and all(a["tail_s"] > b["tail_s"] for a, b in zip(cuts, cuts[1:]))
    assert set(outcomes) == {c["action"] for c in cuts} | {row["retry_action"]}
    for key, result in outcomes.items():
        assert len(key) == 64 and result["success"] == (result["pos_diff"] < 20 and result["angle_diff_deg"] < 20)
    best = center = float("inf")
    for cut in cuts:
        scores = cut["scores"]
        assert len(scores) == 8
        best = min(best, *scores)
        center = min(center, *(scores[i] for i in (0, 2, 4)))
        assert (cut["best"], cut["center"]) == (best, center)
        assert cut["cost"] == (center if cut["neighborhood"] > center else best)


def read(root, model, split):
    folder = root / model
    spec = json.loads((ROOT / "experiments/configs" / (PUSHT_METHOD[model] + ".json")).read_text())
    manifest = (root / "manifests" / f"pusht_{split}.json").read_bytes()
    episodes = json.loads(manifest)
    if split == "fresh84":
        assert episodes == fresh_windows(root / "manifests")
    elif split == "train185":
        assert len(episodes) == 185
    else:
        assert split == A and len(episodes) == 96
    rows = []
    for rank in range(4):
        assert (folder / f"rank_{rank}.exit").read_text().strip() == "0"
        part = (folder / split / f"branch_{rank}of4.jsonl").read_text().splitlines()
        shard = [json.loads(line) for line in part]
        assert [r["episode"] for r in shard] == episodes[rank::4]
        for r in shard:
            assert r["manifest_sha256"] == digest(manifest) and r["model"] == model
            assert r["split"] == split and r["spec"] == spec
            verify_trace(r)
        rows.extend(shard)
    rows.sort(key=lambda r: r["episode"]["ep_id"])
    assert [r["episode"]["ep_id"] for r in rows] == list(range(len(episodes)))
    return rows


def inputs(r):
    c = r["cuts"][-1]
    return features(c["cost"], r["first"], r["cem_best"], r["cuts"][0]["best"],
                    c["best"], c["center"], c["neighborhood"])


def original(r, t=10):
    return r["cuts"][t]["cost"] / max(r["first"], 1e-6) > r["spec"]["restart_plateau_ratio"]


def outcome(r, t, retry):
    cut = r["cuts"][t]
    use = retry and r["retry_cost"] < cut["cost"]
    return r["outcomes"][r["retry_action"] if use else cut["action"]]["success"]


def train_ranker(x, y, name):
    if name == "ratio":
        return dict(weights=[1., 0., 0., 0., 0.], intercept=0.)
    mean = x.mean(axis=0)
    scale = x.std(axis=0)
    scale[scale == 0] = 1.
    z = (x - mean) / scale
    w = np.linalg.solve(z.T @ z + np.eye(z.shape[1]), z.T @ (y - y.mean())) / scale
    return dict(weights=w.tolist(), intercept=float(y.mean() - mean @ w))


def order(scores):
    return np.argsort(-np.asarray(scores), kind="stable")


def priority(delta, n):
    # Preserve both models, then use the fewest retries. If infeasible,
    # maximize the worse change, then the combined change.
    if min(delta) >= 0:
        return (1, -n, min(delta), sum(delta))
    return (0, min(delta), sum(delta), -n)


def midpoint(rows):
    ratios = np.array([r["cuts"][5]["center"] / r["first"] for r in rows])
    missed = np.array([outcome(r, 10, original(r)) and not outcome(r, 5, original(r, 5)) for r in rows])
    folds = np.array([r["episode"]["ep_id"] % 5 for r in rows])
    def boundary(mask):
        return float(ratios[mask & missed].min(initial=.45))
    limits = [boundary(folds != i) for i in range(5)]
    held = ratios < np.array(limits)[folds]
    return dict(limit=boundary(np.ones(len(rows), dtype=bool)), examples=int(missed.sum()),
                fold_limits=limits, oof_stopped=int(held.sum()), oof_missed=int((held & missed).sum()))


def calibrate(rows):
    x = np.array([inputs(r) for r in rows])
    fail = np.array([1 - outcome(r, 10, False) for r in rows])
    gain = np.array([outcome(r, 10, True) - outcome(r, 10, False) for r in rows])
    folds = np.array([r["episode"]["ep_id"] % 5 for r in rows])
    by_model = np.array([[r["model"] == m for m in MODELS] for r in rows], dtype=int)
    reference = np.array([original(r) for r in rows])
    limit = int(reference.sum())
    base = (by_model * gain[:, None])[reference].sum(axis=0)
    models = {}
    for name in RANKERS:
        target = fail if name == "risk" else gain
        held = np.empty(len(rows))
        for fold in range(5):
            valid = folds == fold
            rule = train_ranker(x[~valid], target[~valid], name)
            held[valid] = [score(rule, a) for a in x[valid]]
        ranked = order(held)
        changes = np.vstack([np.zeros(len(MODELS), dtype=int),
                             np.cumsum((by_model * gain[:, None])[ranked[:limit]], axis=0)]) - base
        n = max(range(limit + 1), key=lambda k: priority(changes[k], k))
        rule = train_ranker(x, target, name)
        sorted_scores = sorted((score(rule, a) for a in x), reverse=True)
        if n == 0:
            cutoff = sorted_scores[0]
        elif n == len(rows):
            cutoff = sorted_scores[-1] - 1.
        else:
            cutoff = (sorted_scores[n-1] + sorted_scores[n]) / 2
        assert sum(v > cutoff for v in sorted_scores) == n
        models[name] = dict(gate=dict(rule, threshold=cutoff), retries=n,
                            oof_delta=changes[n].tolist(), oof_retries=by_model[ranked[:n]].sum(0).tolist())
    winner = max(RANKERS, key=lambda a: priority(models[a]["oof_delta"], models[a]["retries"]))
    return dict(models=list(MODELS), n=len(rows), reference_retries=limit, reference_gain=base.tolist(),
                rankers=models, chosen=winner, midpoint=midpoint(rows))


def stopping_step(cuts, method):
    if isinstance(method, int):
        return method
    last_best = last_both = 0
    for t in range(1, 10):
        if cuts[t]["best"] < cuts[t-1]["best"]:
            last_best = t
        if last_best == t or cuts[t]["center"] < cuts[t-1]["center"]:
            last_both = t
        if method == "record" and t - last_best >= 3:
            return t
        if method == "remaining" and cuts[t]["best"] < cuts[0]["best"] and t - last_both >= 10 - t:
            return t
    assert method in ("record", "remaining")
    return 10


def describe(rows, steps, triggers, weights):
    ref = np.array([outcome(r, 10, original(r)) for r in rows], dtype=int)
    result = np.array([outcome(r, t, v) for r, t, v in zip(rows, steps, triggers)], dtype=int)
    delta = result - ref
    times = np.array([r["forced_s"] - (not v) * r["retry_s"] - r["cuts"][t]["tail_s"]
                      for r, t, v in zip(rows, steps, triggers)])
    ref_time = np.array([r["forced_s"] - (not original(r)) * r["retry_s"] for r in rows])
    useful = [outcome(r, t, True) - outcome(r, t, False)
              for r, t, v in zip(rows, steps, triggers) if v]
    return dict(success=int(result.sum()), updates=int(sum(steps)), retries=int(sum(triggers)),
                retry_wins=useful.count(1), retry_losses=useful.count(-1),
                saved_pct=float(100 * (1 - times.sum() / ref_time.sum())), estimate_s=float(times.sum()),
                gained=np.where(delta > 0)[0].tolist(), lost=np.where(delta < 0)[0].tolist(),
                ci_pp=np.percentile(weights @ delta * 100, [2.5, 97.5]).tolist())


def evaluate(rows, rules):
    n = len(rows)
    groups, ix = np.unique([r["episode"]["traj_id"] for r in rows], return_inverse=True)
    draws = np.random.default_rng(0).integers(len(groups), size=(10000, len(groups)))
    counts = np.zeros(draws.shape, dtype=int)
    np.add.at(counts, (np.arange(len(draws))[:, None], draws), 1)
    weights = counts[:, ix]
    weights = weights / weights.sum(axis=1, keepdims=True)
    full = [10] * n
    result = {}
    for method in [*range(11), "record", "remaining"]:
        steps = [stopping_step(r["cuts"], method) for r in rows]
        result[str(method)] = describe(rows, steps, [original(r, t) for r, t in zip(rows, steps)], weights)
    for name, flag in [("none", False), ("all", True)]:
        result[name] = describe(rows, full, [flag] * n, weights)
    steps = [5 if r["cuts"][5]["center"] / r["first"] < rules["midpoint"]["limit"] else 10 for r in rows]
    result["guarded5"] = describe(rows, steps, [original(r, t) for r, t in zip(rows, steps)], weights)
    for name, item in rules["rankers"].items():
        gate = item["gate"]
        scores = [score(gate, inputs(r)) for r in rows]
        result[name] = describe(rows, full, [s > gate["threshold"] for s in scores], weights)
        same = np.zeros(n, dtype=bool)
        same[order(scores)[:result["10"]["retries"]]] = True
        result[name + "_matched"] = describe(rows, full, same.tolist(), weights)
    return dict(n=n, origins=len(groups), policies=result)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("--fit-only", action="store_true")
    args = p.parse_args()
    train = [r for m in MODELS for r in read(args.root, m, "train185")]
    rules = calibrate(train)
    save(args.root / "gates.json", rules)
    print(json.dumps(rules, indent=2))
    if not args.fit_only:
        for split in SPLITS[1:]:
            summaries = {m: evaluate(read(args.root, m, split), rules) for m in MODELS}
            save(args.root / (split + ".json"), summaries)
