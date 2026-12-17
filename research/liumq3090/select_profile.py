"""Screen by matched episode index. Separate tuning cases from subsequent evaluation."""
from pathlib import Path
from statistics import geometric_mean, median, quantiles
import sys

from dispatch import rows
from sweep import ALL, ARMS, DEV


def load(folder, arm=None):
    calls, episodes = [], []
    for r in rows(folder):
        if "plan_s" in r:
            assert r["guide"] is False and r["plan_s"] > 0
            if arm:
                assert abs(r["var_scale"] - int(arm[4:])/100) < 1e-6
                if not calls or arm.startswith("cold"):
                    assert not r["used_warm_start"]
            calls.append(r)
        elif "episode" in r:
            assert r["episode"] == len(episodes) and len(calls) == 7
            if arm and arm.startswith("warm"):
                assert any(c["used_warm_start"] for c in calls)
            episodes.append((int(r["success"]), [c["plan_s"] for c in calls]))
            calls = []
    return episodes


def metrics(eps):
    t = [s for _, ts in eps for s in ts]
    return sum(w for w, _ in eps), median(t), quantiles(t, n=100, method="inclusive")[94]


def compare(root, arm, full=False, exclude_dev=False):
    total, old, count, ratios = 0, 0, 0, []
    for task, model in ALL if full else DEV:
        key = f"{task}_{model}"
        start = 12 if exclude_dev and (task, model) in DEV else 0
        ref = load(root.parent/"fp32-no-guide-v1"/f"liumq3090_{key}")
        assert len(ref) == 48
        folder = root/("full" if full else "dev")/f"{arm}_{key}"
        data = load(folder, arm)
        if len(data) <= start:
            return None
        n = len(data) - start
        w, p, tail = metrics(data[start:])
        b, q, _ = metrics(ref[start:len(data)])
        pairs = list(zip(ref[start:len(data)], data[start:]))
        gains = sum(a[0] < b[0] for a, b in pairs)
        losses = sum(a[0] > b[0] for a, b in pairs)
        lines.append(f"| {arm} | {key} | {b}/{n} | {w}/{n} | {q:.2f} | {p:.2f} | {tail:.2f} | {gains} | {losses} |")
        ratios.append(p/q)
        count += n
        total += w
        old += b
    return count, total-old, geometric_mean(ratios)


def header(title):
    lines.extend(["", "## " + title, "",
                  "| Profile | Setting | Reference | Profile wins | Ref P50 | P50 | P95 | Gained | Lost |",
                  "|---|---|---:|---:|---:|---:|---:|---:|---:|"])


if __name__ == "__main__":
    root = Path(sys.argv[1])
    lines = ["# MetaWorld without hand guidance", "", "Times in seconds per call. Reference uses scale 1 without warm start."]
    header("Screen")
    eligible = []
    for arm in ARMS:
        result = compare(root, arm)
        if result:
            n, gain, ratio = result
            if n == 24 and gain > 0 and ratio <= 1.05:
                eligible.append((gain, -ratio, arm))
    winner = max(eligible)[2] if eligible else ""
    complete = all((root/"dev"/f"{a}_{t}_{m}"/"done").exists() for a in ARMS for t,m in DEV)
    if not complete:
        winner = ""
    lines.extend(["", f"Selection status: {(winner or 'none qualified') if complete else 'pending'}."])
    if "--report" in sys.argv and winner:
        for exclude, title in [(False, "All episodes"), (True, "Excluding 24 screening episodes")]:
            header(title)
            result = compare(root, winner, True, exclude)
            if result:
                n, gain, ratio = result
                lines.extend(["", f"Net wins {gain:+d} over {n} episodes. Geometric mean P50 ratio {ratio:.4f}."])
    if "--preview" in sys.argv:
        print("\n".join(lines))
    else:
        assert all((root/"dev"/f"{a}_{t}_{m}"/"done").exists() for a in ARMS for t,m in DEV)
        (root/"results.md").write_text("\n".join(lines)+"\n")
        print(winner)
