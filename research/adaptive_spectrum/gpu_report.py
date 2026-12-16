"""Read completed GPU pairs without including a partially written episode."""
import json
from pathlib import Path
from statistics import median, mean, quantiles
import sys

rows = [json.loads(line) for line in Path(sys.argv[1]).read_text().splitlines(keepends=True)
        if line.endswith("\n")]
assert [r["ep"]["ep_id"] for r in rows] == list(range(len(rows)))
print(len(rows), "paired episodes")
if not rows:
    sys.exit()
for arm in ("fixed", "elite"):
    times = [r[arm]["plan_s"] for r in rows]
    print(arm, "p50", median(times), "p95", quantiles(times, n=100, method="inclusive")[94] if len(rows)>1 else "-")
    print("best costs", [round(mean(r[arm]["trace"][i][0] for r in rows), 5) for i in range(5)])
    for act in ("mean", "best"):
        print(act, "wins", sum(r[arm][act]["success"] for r in rows),
              "distance", mean(r[arm][act]["state_dist"] for r in rows))
for act in ("mean", "best"):
    for a,b in [(False, True),(True, False)]:
        print(act, a,b,[r["ep"]["ep_id"] for r in rows
                         if r["fixed"][act]["success"] == a and r["elite"][act]["success"] == b])
