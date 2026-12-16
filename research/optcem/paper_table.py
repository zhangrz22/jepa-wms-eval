"""Emit complete RTX 3090 cells only, including per-plan latency."""
from pathlib import Path
from statistics import median, quantiles
import sys

from dispatch import rows

base = Path(sys.argv[1]) if len(sys.argv)>1 else Path("/data3/zhangrongzhou/world-model")
print("| Task | Model | CEM-Opt | + fixed spectrum | Hybrid | Hybrid speedup vs CEM-Opt |")
print("|---|---|---|---|---|---:|")
for task in ("pusht", "pointmaze", "wall", "reach", "reach-wall"):
    closed = task.startswith("reach")
    n = 48 if closed else 96
    for model in ("dino-wm", "jepa-wm"):
        cells, times = [], []
        for method in ("optcem", "optcem-spectral", "liumq3090"):
            folder = base / method / "fp32-v1" / f"{method}_{task}_{model}"
            data = rows(folder)
            eps = [r for r in data if "episode" in r]
            plans = [r["plan_s"] for r in data if "plan_s" in r]
            if sorted(r["episode"] for r in eps) != list(range(n)) or len(plans) != n*(7 if closed else 1):
                cells.append("—")
                times.append(None)
                continue
            assert data[0]["matmul" if method=="liumq3090" else "precision"] == "highest"
            wins = sum(int(r["success"]) for r in eps)
            times.append(median(plans))
            p95 = quantiles(plans, n=100, method="inclusive")[94]
            cells.append(f"{wins}/{n} · {times[-1]:.2f} / {p95:.2f}")
        ratio = f"{times[0]/times[-1]:.2f}×" if times[0] and times[-1] else "—"
        print("|", " | ".join([task,model,*cells,ratio]), "|")
