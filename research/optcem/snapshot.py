"""Generate the four-task table from completed runs only."""
from pathlib import Path
from statistics import median

from dispatch import rows
from native_report import report

BASE = Path("/data3/zhangrongzhou/world-model")
TASKS = {"pusht": "Push-T", "pointmaze": "PointMaze", "wall": "Wall", "reach-wall": "Reach-Wall"}
METHODS = {"original-cem": "CEM", "optcem": "CEM-Opt", "costgrad": "COSTGRAD",
           "icem": "iCEM", "mppi": "MPPI", "gradcem": "GradCEM", "liumq3090": "SPAR"}
# Full original CEM win counts from docs/BASELINE_SUPPLEMENT.md, DINO then JEPA.
CEM_WINS = {"pusht": (62, 62), "pointmaze": (77, 83), "wall": (61, 72)}


def folder(method, task, model):
    if method == "costgrad":
        if task == "reach-wall":
            return BASE / method / "reach-guide-v1" / model
        return BASE / method / "paper-v1" / f"{method}_{task}_{model}"
    if task == "reach-wall" and method != "liumq3090":
        directory = "reach-guide-v1" if model == "jepa-wm" else "reach-guide-dino-v1"
        if method == "fixed-hybrid":
            return BASE / directory / "spar5"
        name = "gradcem-retry" if (method, model) == ("gradcem", "jepa-wm") else method
        return BASE / directory / name
    if method == "fixed-hybrid":
        return BASE / "ablation" / "fp32-v1" / f"{method}_{task}_{model}"
    if (method, task, model) == ("liumq3090", "pusht", "jepa-wm"):
        return BASE / method / "pusht-jepa-v1/std80"
    version = "balanced-v1" if method == "icem" else "fp32-v1"
    return BASE / method / version / f"{method}_{task}_{model}"


def cell(method, task, model):
    guided = task == "reach-wall"
    n = 48 if guided else 96
    if method == "original-cem" and not guided:
        wins = CEM_WINS[task][int(model == "jepa-wm")]
        root = BASE / "original-cem/timing-four-v1"
        if not (root / f"original-cem_{task}_{model}/done").exists():
            return ""
        plans = [r for r in rows(root / f"original-cem_{task}_{model}") if "plan_s" in r]
        assert len(plans) == 4
    else:
        records = rows(folder(method, task, model))
        episodes = [r for r in records if "episode" in r]
        if len(episodes) < n:
            return ""
        assert [r["episode"] for r in episodes] == list(range(n))
        assert all(r["success"] in (0, 1) for r in episodes)
        wins = sum(int(r["success"]) for r in episodes)
        plans = [r for r in records if "plan_s" in r]
        assert len(plans) == n * (7 if guided else 1)
        assert all(r.get("guide", False) == guided for r in plans)
        if method == "fixed-hybrid":
            for plan in plans:
                passes = 1 + int(plan["did_restart"])
                assert plan["cem_iters"] == 5 * passes and plan["adam_steps_run"] == 10 * passes
        if method == "costgrad":
            assert all(p["tokens"] == 128 and p["method"] == "costgrad" for p in plans)
        if method == "spectral-short" and guided:
            assert all(p["cem_iters"] == 5 and p["total_candidates"] == 750 and
                       p["adam_steps_run"] == 0 and not p["did_restart"] for p in plans)
        if method == "icem":
            assert all(r["counts"][0] in (240, 243) for r in plans)
    seconds = median(r["plan_s"] for r in plans)
    return f"{wins}/{n} ({wins/n:.2%}) · {seconds:.2f}s"


def main():
    report(BASE / "original-cem/timing-four-v1")
    print("| 任务 | 模型 | " + " | ".join(METHODS.values()) + " |")
    print("|---|---|" + "---:|" * len(METHODS))
    for task, label in TASKS.items():
        for model in ("dino-wm", "jepa-wm"):
            cells = [cell(method, task, model) for method in METHODS]
            print(f"| {label} | {model.upper()} | " + " | ".join(cells) + " |")


if __name__ == "__main__":
    main()
