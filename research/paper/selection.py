"""Compare decisions from the same candidate populations."""
import json
from pathlib import Path
import sys

import matplotlib.pyplot as plt
import numpy as np

rows = [json.loads((Path(sys.argv[1])/f"{i}.json").read_text()) for i in range(21)]
assert all(r["i"] == i for i,r in enumerate(rows))
arms = ["mean", "best", "refined", "checked"]
s = np.array([r["scores"] for r in rows])
assert s.shape == (21,11,8)
ok = np.array([[r[k]["success"] for k in arms] for r in rows],int)
cost = np.column_stack((s[:,0,:2],s.min((1,2))))
rng = np.random.default_rng(2026)
print("success",ok.sum(0),"median J",np.median(cost,0),"mean seed winners",
      sum(r["path"] in [0,2,4] for r in rows),"changed",
      sum(not np.allclose(r["checked"]["actions"],r["refined"]["actions"]) for r in rows))
print("median drop vs better seed",np.median(1-cost[:,2]/cost[:,:2].min(1)),
      "mean higher J",sum(cost[:,0]>cost[:,1]))
for i,j in [(0,1),(0,2),(1,2),(2,3),(0,3)]:
    d = ok[:,j]-ok[:,i]
    print(i,j,"gain/loss",np.where(d>0)[0],np.where(d<0)[0],
          np.percentile(rng.choice(d,(10000,21)).mean(1),[2.5,97.5]))
fig, ax = plt.subplots(2, 3, figsize=(9,5.4), layout="constrained")
for line, idx in enumerate([np.where(ok[:,1]>ok[:,0])[0][0],np.where(ok[:,1]<ok[:,0])[0][0]]):
    r = rows[idx]
    print("scene",idx,cost[idx])
    for col, key in enumerate(["mean","best","checked"]):
        a = ax[line,col]
        xy = np.vstack([r["start"][:5],r[key]["xy"]])
        for j,color in [(0,"#1a6790"),(2,"#be5420")]:
            x,y = xy[:,j:j+2].T
            a.plot(x,y,c=color,lw=2)
            a.scatter(x[::5],y[::5],s=10,color=color)
            a.scatter(x[0],y[0],s=38,facecolor="white",edgecolor=color,zorder=3)
            a.scatter(x[-1],y[-1],s=36,c=color,marker="s")
            a.scatter(*r["goal"][j:j+2],s=80,color=color,marker="x",zorder=4)
        a.set_aspect("equal")
        a.set_title(["Elite mean","Best sample","After refinement + check"][col],fontsize=10)
        a.set_xlabel("Success" if ok[idx,arms.index(key)] else "Failure",color="#147451" if r[key]["success"] else "#b03240")
        if not col:
            a.set_ylabel(f"Scene {idx}")
        a.tick_params(labelsize=8)
        a.grid(alpha=.16)
        a.spines[["top","right"]].set_visible(False)
    lim = np.array([a.axis() for a in ax[line]])
    for a in ax[line]:
        a.axis([lim[:,0].min()-4,lim[:,1].max()+4,lim[:,3].max()+4,lim[:,2].min()-4])
fig.savefig(Path(__file__).resolve().parents[2]/"docs/figures/push-decisions.png",dpi=220)

fig, axes = plt.subplots(1, 2, figsize=(8.6,3.4), layout="constrained")
left, right = axes
for i,r in enumerate(rows):
    sizes = []
    for k in arms:
        e = np.array(r[k]["xy"][-1])[:4] - np.array(r["goal"])[:4]
        sizes.append(np.linalg.norm(e))
    color = "#aa392f" if i == 13 else "#1e637c"
    right.plot(range(4),sizes,"o-",ms=3,lw=1,alpha=1 if i == 13 else .42,color=color)
inc = np.minimum.accumulate(s.min(axis=2),axis=1)
rel = inc / inc[:,:1]
q = np.percentile(rel,[25,50,75],axis=0)
left.fill_between(range(11),q[0],q[2],color="#b9dce4",label="Middle 50%")
left.plot(q[1],color="#1e637c",label="Median",marker=".")
left.set(xlabel="Adam updates",ylabel="Best cost / initial best cost",title="Predicted objective")
left.legend(frameon=False)
right.axhline(20,ls="--",lw=1,color="black")
right.set_xticks(range(4),labels=["Mean","Best","Refined","Checked"])
right.set(yscale="log",ylabel="Position error (log scale)",title="Simulator replay")
right.set_yticks([5,10,20,50,100,200],labels=[5,10,20,50,100,200])
for a in axes:
    a.spines[["top","right"]].set_visible(False)
    a.grid(alpha=.13)
fig.savefig(Path(__file__).resolve().parents[2]/"docs/figures/refinement-cost.png",dpi=220)
print("relative cost",q[1])
# Any decision changed by the check is the best mean-start iterate.
changed = np.array([not np.allclose(r["checked"]["actions"],r["refined"]["actions"]) for r in rows])
checked = np.where(changed, s[:,:,[0,2,4]].min((1,2)), s.min((1,2)))
print("checked median J", np.median(checked))
