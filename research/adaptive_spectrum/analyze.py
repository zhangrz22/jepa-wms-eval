"""Paired summaries, with a descriptive episode bootstrap on development data."""
import json
import sys
from pathlib import Path

import numpy as np

folder = Path(sys.argv[1])


def rows(name):
    return [json.loads(line) for line in (folder / name).read_text().splitlines() if line.startswith('{"ep":')]


data = rows("replay.log" if (folder / "replay.log").exists() else "probe.log")
ac = rows("nonzero.log")
n = min(len(data), len(ac))
data = data[:n]
for i, row in enumerate(data):
    assert row["ep"] == ac[i]["ep"] == i
    row["ac"] = ac[i]

assert n == 21, "Need complete paired results"
print("episodes", n)
power = np.array([r["power"] for r in data])
m = np.full(16, 2.)
m[[0, -1]] = 1
fixed = np.maximum(np.arange(16), 1.)**-2
fixed *= 30 / (fixed @ m)
grad = 2 * power - fixed
print("DC prior, mixed, gradient", fixed[0]/30, power[:, 0].mean()/30, grad[:, 0].mean()/30)
print("gradient median seconds", np.median([r["grad_s"] for r in data]))
indices = np.random.default_rng(42).integers(n, size=(10000, n))
for arm, p in (("fixed", fixed), ("adaptive", power), ("other", np.roll(power, 1, axis=0)), ("ac", None)):
    if p is None:
        p = power.copy()
        p[:, 1:] *= ((30-fixed[0])/(30-power[:, 0]))[:, None]
        p[:, 0] = fixed[0]
    gain = np.sqrt(((p * grad) @ m) / ((fixed * grad) @ m))
    print(arm, "linear std ratio", np.mean(gain), "score seconds", np.median([r[arm]["seconds"] for r in data]))
    for metric in ("best", "top3"):
        values = np.array([r[arm][metric] for r in data])
        print(metric, "mean", values.mean())
        for ref in ("fixed", "other") if arm == "adaptive" else ("fixed",):
            delta = values - [r[ref][metric] for r in data]
            print("vs", ref, "wins", sum(delta < -1e-6), "delta", delta.mean(),
                  "CI", np.percentile(delta[indices].mean(axis=1), [2.5,97.5]))
    if "replay" in data[0][arm]:
        print("wins", sum(r[arm]["replay"]["success"] for r in data),
              "state_dist", np.mean([r[arm]["replay"]["state_dist"] for r in data]))
