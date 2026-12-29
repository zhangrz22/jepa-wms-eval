"""Rebuild paper tables from completed single-rank records."""
import argparse
import json
from pathlib import Path
from statistics import geometric_mean
import numpy as np
import matplotlib.pyplot as plt


def rows(folder):
    files = list(folder.glob("*/*/*/simu_env_planning/*/planning-0.jsonl"))
    if len(files) != 1:
        raise ValueError(f"Expected one completed run under {folder}, got {len(files)}")
    return [json.loads(line) for line in files[0].read_text().splitlines()]


parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("base", type=Path)
parser.add_argument("--hybrid", default="adaptive", help="Historical adaptive run directory and prefix")
parser.add_argument("--output", type=Path, required=True)
args = parser.parse_args()
base = args.base
names = ["CEM-Opt", "Spectral", "iCEM", "MPPI", "GradCEM", "Hybrid", "Short", "Fixed"]
methods = ["optcem", "optcem-spectral", "icem", "mppi", "gradcem", args.hybrid, "spectral-short", "fixed-hybrid"]
fig, axes = plt.subplots(1, 2, figsize=(9, 3.6), layout="constrained")
for closed in [False, True]:
    n = 48 if closed else 96
    tasks = ["reach", "reach-wall"] if closed else ["pusht", "pointmaze", "wall"]
    wins, times = [], []
    for task in tasks:
        for model in ("dino-wm", "jepa-wm"):
            line, w, t = [], [], []
            for k, m in enumerate(methods[:6 if closed else 8]):
                records = rows(base / (m if k < 6 else "ablation") /
                               ("balanced-v1" if k == 2 else "fp32-no-guide-v1" if closed and k == 5 else "fp32-v1") / f"{m}_{task}_{model}")
                eps = [r for r in records if "episode" in r]
                calls = [r for r in records if "plan_s" in r]
                assert [e["episode"] for e in eps] == list(range(n))
                assert len(calls) == n * (7 if closed else 1)
                lat = np.array([r["plan_s"] for r in calls])
                w.append(int(sum(e["success"] for e in eps)))
                t.append(np.median(lat))
                line.append(f"{w[-1]} · {t[-1]:.2f}/{np.percentile(lat,95):.2f}")
                if k in (5,7) and not closed:
                    retry = np.array([r["did_restart"] for r in calls], bool)
                    rounds = np.array([r["cem_iters"] for r in calls])-5*retry
                    q = np.array([r["total_candidates"] for r in calls])
                    width = 300 if model.startswith("dino") else 150
                    assert np.all(q == width*(rounds+5*retry)+96*(1+retry))
                    print(task, model, m, "R, early, retry, Q, no/yes median, peak GiB",
                          round(rounds.mean(),2), sum(rounds<5), sum(retry), round(q.mean()),
                          *[round(np.median(lat[z]),2) if z.any() else '-' for z in (~retry,retry)],
                          round(max(r["peak_bytes"] for r in calls)/2**30,2))
            wins.append(w)
            times.append(t)
            print('|',task,model,'|',' | '.join(line),'|')
    print(np.sum(wins,0), [round(geometric_mean(np.array(times)[:,5]/v),3) for v in np.array(times).T])
    if not closed:
        for j, ax in enumerate(axes):
            x = [geometric_mean(v) for v in np.array(times)[j::2].T]
            y = np.mean(wins[j::2],0)*100/n
            for i, name in enumerate(names):
                color = ["#59636e","#177765","#98511e","#606d9b","#787878","#b42b46","#597aaa","#183e70"][i]
                ax.scatter(x[i],y[i],color=color,s=48,marker="D" if i==5 else "o")
                dx,dy = [(-5,4) if not j else (-5,-18),(-5,4),(4,-11),(-5,-11) if not j else (-5,5),(5,2),(5,-1),(4,-10),(-4,5) if not j else (-5,-4)][i]
                ax.annotate(name,(x[i],y[i]),xytext=(dx,dy),textcoords="offset points",
                            ha="right" if dx<0 else "left",fontsize=9,color=color)
            ax.set(xscale="log", xlabel="Geometric mean of median seconds", ylim=(23,100),
                   xlim=(3,120), title=["DINO-WM","JEPA-WM"][j])
            ax.set_xticks([5,10,20,40,80],labels=[5,10,20,40,80])
            ax.grid(alpha=.17)
            ax.spines[["top","right"]].set_visible(False)
            print(x,y)
axes[0].set_ylabel("Success across three tasks (%)")
fig.savefig(args.output,dpi=220)
