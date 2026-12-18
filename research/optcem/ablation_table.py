"""Build the single ablation table from completed, matched-protocol records."""
from snapshot import BASE, TASKS, cell, rows
from statistics import median


def control(method, task, model):
    if method == "spectral-short" and task == "reach-wall":
        return cell(method, task, model)
    key = f"{method}_{task}_{model}"
    source = "ablation" if method == "spectral-short" else "liumq3090"
    data = rows(BASE / source / "fp32-v1" / key)
    guided = task == "reach-wall"
    count = 48 if guided else 96
    eps = [r for r in data if "episode" in r]
    plans = [r for r in data if "plan_s" in r]
    assert [r["episode"] for r in eps] == list(range(count))
    assert len(plans) == count * (7 if guided else 1)
    assert all(p.get("guide", False) == guided for p in plans)
    wins = sum(int(e["success"]) for e in eps)
    p50 = median(p["plan_s"] for p in plans)
    return f"{wins}/{count} ({wins/count:.2%}) · {p50:.2f}s"


def main():
    print("# SPAR-5 消融实验\n")
    print("| 任务 | 模型 | CEM-Opt | Spectral | Spectral-5 | Adaptive | SPAR-5 |")
    print("|---|---|---:|---:|---:|---:|---:|")
    for task, name in TASKS.items():
        for model in ("dino-wm", "jepa-wm"):
            cells = [cell("optcem", task, model), cell("optcem-spectral", task, model),
                     control("spectral-short", task, model), control("liumq3090", task, model),
                     cell("fixed-hybrid", task, model)]
            print(f"| {name} | {model.upper()} | " + " | ".join(cells) + " |")
    print("""
每格为成功局数/总局数（成功率）和单次规划 P50。Reach-Wall 统一开启手部引导，空格表示没有完整结果。

- **CEM-Opt** 保留完整 CEM 预算，仅优化预测器执行和中间结果计算。
- **Spectral** 在 CEM-Opt 上加入时间相关的频谱采样，候选数和轮数保持不变。
- **Spectral-5** 缩减候选预算，固定搜索五轮，直接执行精英均值。
- **Adaptive** 根据收敛状态切换到多起点精炼。开环允许条件重启，Reach-Wall 关闭重启。
- **SPAR-5** 每次先做五轮频谱搜索，再从八个起点并行执行十步 Adam 精炼。若保留动作的代价仍高于首轮最低代价的 45%，重新搜索和精炼一次，保留代价更低的动作。""")


if __name__ == "__main__":
    main()
