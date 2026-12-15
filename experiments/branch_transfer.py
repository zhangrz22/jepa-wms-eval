"""Fit two stopping times on source model(s) and audit transfer on paired replay logs."""
import argparse
import csv
from pathlib import Path

from branch_value import MODELS, SPLITS, original, outcome, read, save


def ratio(row, step):
    return row["cuts"][step]["center"] / row["first"]


def success(row, step):
    return outcome(row, step, original(row, step))


def missed(row, step):
    return success(row, 10) and not success(row, step)


def decide(rule, row):
    return rule["short"] if ratio(row, rule["short"]) < rule["limit"] else rule["long"]


def fit(rows):
    def safe(t):
        return all(not missed(r, t) and (original(r) or not original(r, t)) for r in rows)

    long = next(t for t in range(11) if safe(t))
    best = dict(short=long, long=long, limit=0., saved_updates=0)
    for t in reversed(range(long)):
        limit = min([r["spec"]["restart_plateau_ratio"] for r in rows] +
                    [ratio(r, t) for r in rows if missed(r, t)])
        saved = (long - t) * sum(ratio(r, t) < limit for r in rows)
        if saved > best["saved_updates"]:
            best = dict(short=t, long=long, limit=limit, saved_updates=saved)
    for r in rows:
        t = decide(best, r)
        assert not missed(r, t) and (original(r) or not original(r, t))
    return best


def record(r, rule, fold):
    short, long = rule["short"], rule["long"]
    actual = decide(rule, r)
    if actual < long:
        assert not original(r, actual)
    log = dict(ep_id=r["episode"]["ep_id"], fold=fold, chosen=actual, ratio=ratio(r, short))
    for key, t in (("main", 10), ("fixed", long), ("short", short), ("adaptive", actual)):
        retry = original(r, t)
        elapsed = r["forced_s"] - (not retry) * r["retry_s"] - r["cuts"][t]["tail_s"]
        log[key] = dict(success=int(success(r, t)), retries=int(retry), updates=t, seconds=elapsed)
    return log


def summarize(logs):
    for fold in sorted({r["fold"] for r in logs}):
        group = [r for r in logs if r["fold"] == fold]
        p = sum(r["chosen"] < r["fixed"]["updates"] for r in group) / len(group)
        for r in group:
            r["random"] = {k: (1 - p) * v + p * r["short"][k] for k, v in r["fixed"].items()}
    assert abs(sum(r["random"]["updates"] - r["chosen"] for r in logs)) < 1e-8
    main = sum(r["main"]["seconds"] for r in logs)
    for key in ("main", "fixed", "adaptive", "random"):
        totals = {k: sum(r[key][k] for r in logs) for k in logs[0]["main"]}
        diff = [r[key]["success"] - r["main"]["success"] for r in logs]
        totals.update(gains=sum(max(d, 0) for d in diff), losses=sum(max(-d, 0) for d in diff),
                      saved_pct=100 * (1 - totals["seconds"] / main))
        yield dict(policy=key, n=len(logs), **{k: round(v, 6) for k, v in totals.items()})


def study(root, out):
    data = {s: {m: read(root, m, s) for m in MODELS} for s in SPLITS}
    train = data["train185"]
    assert len(MODELS) == 2
    episodes = [r["episode"] for r in train[MODELS[0]]]
    assert episodes == [r["episode"] for r in train[MODELS[1]]]
    assert len({e["traj_id"] for e in episodes}) == len(episodes)
    details, table = {}, []
    for src in ("pooled", *MODELS):
        sources = MODELS if src == "pooled" else [src]
        pool = [r for m in sources for r in train[m]]
        rules = {str(i): fit([r for r in pool if r["episode"]["ep_id"] % 5 != i]) for i in range(5)}
        rules["full"] = fit(pool)
        details[src] = dict(rules=rules, evaluation={})
        for model in MODELS:
            if model == src:
                continue
            results = details[src]["evaluation"][model] = {}
            for split, by_model in data.items():
                label = "oof" if split == "train185" else split
                logs = results[label] = []
                for r in by_model[model]:
                    fold = str(r["episode"]["ep_id"] % 5) if label == "oof" else "full"
                    logs.append(record(r, rules[fold], fold))
                for stats in summarize(logs):
                    table.append(dict(source=src, target=model, split=label, **stats))
    out.mkdir(exist_ok=True, parents=True)
    save(out / "transfer.json", details)
    with (out / "transfer.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=table[0], lineterminator="\n")
        writer.writeheader()
        writer.writerows(table)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    study(args.root, args.out)
