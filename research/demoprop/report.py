"""Print current counts and per-call latency for the DemoProp queue."""
import sys
from pathlib import Path
from statistics import mean, median, quantiles

from dispatch import jobs, rows

root = Path(sys.argv[1])
for name, _, count in jobs():
    folder = root / name
    records = rows(folder)
    episodes = [r for r in records if "episode" in r]
    plans = [r["plan_s"] for r in records if "plan_s" in r]
    status = next((s for s in ("failed", "done") if (folder / s).exists()),
                  "started" if folder.exists() else "queued")
    wins = sum(int(r["success"]) for r in episodes)
    stats = ""
    if plans:
        p95 = quantiles(plans, n=100, method="inclusive")[94] if len(plans) > 1 else plans[0]
        stats = f" calls={len(plans)} p50={median(plans):.2f}s p95={p95:.2f}s"
    if episodes and status == "started":
        eta = mean(r["seconds"] for r in episodes) * (count - len(episodes))
        stats += f" ~{eta/60:.0f}min left"
    print(f"{name:30s} {status:8s} {len(episodes):2d}/{count} wins={wins:2d}{stats}")
