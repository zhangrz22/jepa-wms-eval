import argparse
import json
from pathlib import Path
import numpy as np


def analyze(folder, split):
    tasks = json.loads(Path(__file__).with_name(split+".json").read_text())
    results = {}
    for method in sorted(p.name for p in folder.iterdir() if p.is_dir() and p.name != "audit"):
        rows = [json.loads((folder/method/f"{i}.json").read_text()) for i in range(len(tasks))]
        assert all(r["task"]==t and r["method"]==method for r,t in zip(rows,tasks))
        results[method]=rows
    ref = results["reuse12"]
    rng = np.random.default_rng(881210)
    indices = rng.integers(len(ref),size=(20000,len(ref)))
    summary = {}
    for method,rows in results.items():
        assert all(all(a[k]==b[k] for k in ("initial","goal","gpu")) for a,b in zip(ref,rows))
        seconds=np.array([r["seconds"] for r in rows])
        delta=np.array([int(r["success"])-int(b["success"]) for r,b in zip(rows,ref)])
        summary[method]=dict(n=len(rows),wins=sum(r["success"] for r in rows),
                             gains=int(sum(delta>0)),losses=int(sum(delta<0)),
                             delta_ci=np.quantile(delta[indices].mean(1),[.025,.975]).tolist(),
                             p50=float(np.median(seconds)),p95=float(np.quantile(seconds,.95)))
        comparisons = {}
        for control, matched in results.items():
            if control == method:
                continue
            # Both arms use identical sources, initial frames, goals and devices.
            difference = np.array([int(a["success"]) - int(b["success"]) for a, b in zip(rows, matched)])
            ratio = np.array([b["seconds"] / a["seconds"] for a, b in zip(rows, matched)])
            comparisons[control] = dict(
                gains=int((difference > 0).sum()),
                losses=int((difference < 0).sum()),
                median_speed_ratio=float(np.median(ratio)),
                speed_ratio_ci=np.quantile(np.median(ratio[indices], axis=1), [.025, .975]).tolist(),
                success_difference=float(difference.mean()),
                success_difference_ci=np.quantile(difference[indices].mean(axis=1), [.025, .975]).tolist(),
            )
        summary[method]["paired_comparisons"] = comparisons
    return summary


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("directory",type=Path)
    p.add_argument("split")
    args=p.parse_args()
    print(json.dumps(analyze(args.directory,args.split),indent=2))
