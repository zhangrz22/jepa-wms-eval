"""Print matched-prefix tables from local episode records."""
from datetime import datetime
from pathlib import Path
from statistics import median, quantiles, geometric_mean
from dispatch import rows
from native_report import report

base = Path("/data3/zhangrongzhou/world-model")
methods = dict(optcem="CEM-Opt", **{"optcem-spectral":"固定频谱"}, icem="iCEM", mppi="MPPI", gradcem="GradCEM", liumq3090="Ours")
print("# 规划评测结果汇总\n")
print("[补充基线逐组结果](BASELINE_SUPPLEMENT.md) · [论文附录 D](ICML_DRAFT.md#appendix-d-additional-baselines) · [原始 CEM 计时](#原始-cem-计时)\n")
print(datetime.now().strftime("%Y-%m-%d %H:%M 北京时间"),"· RTX 3090。按同任务同局号截取共同完成部分。iCEM 使用 balanced。闭环 Ours 默认关闭手部引导，带引导版本单列。\n")
for closed in (False, True):
    if closed:
        methods["guided"] = "Ours + Guidance"
    n, calls = (48,7) if closed else (96,1)
    print("##", "闭环任务" if closed else "开放环任务")
    print("\n每格依次为成功局数、单次规划 P50 / P95（秒）。\n")
    print("| 任务 | 模型 | 局数 |", " | ".join(methods.values()),"|")
    print("|---|---|---|"+"---|"*len(methods))
    totals = {m:0 for m in methods}
    times = {m:[] for m in methods}
    count = 0
    for task in (("reach","reach-wall") if closed else ("pusht","pointmaze","wall")):
        for model in ("dino-wm","jepa-wm"):
            series = {}
            for m in methods:
                source = "liumq3090" if m == "guided" else m
                version = "balanced-v1" if m == "icem" else "fp32-v1"
                if closed and m == "liumq3090":
                    version = "fp32-no-guide-v1"
                records = rows(base/source/version/f"{source}_{task}_{model}")
                if closed and source == "liumq3090":
                    assert all(r["guide"] == (m == "guided") for r in records if "plan_s" in r)
                ep = [r for r in records if "episode" in r]
                assert [r["episode"] for r in ep] == list(range(len(ep)))
                series[m] = ep, [r["plan_s"] for r in records if "plan_s" in r]
            k = min(len(e) for e,_ in series.values())
            count += k
            cells = []
            for m,(e,t) in series.items():
                wins = int(sum(r["success"] for r in e[:k]))
                t = t[:k*calls]
                assert len(t)==k*calls
                totals[m] += wins
                times[m].append(median(t))
                cells.append(f"{wins} · {median(t):.2f} / {quantiles(t,n=100,method='inclusive')[94]:.2f}")
            print(f"| {task} | {model} | {k}/{n} |", " | ".join(cells),"|")
    print("\n| 方法 | 成功局数 | 合并成功率 | Ours 相对该方法 P50 加速比的几何平均 |\n|---|---:|---:|---:|")
    for m,label in methods.items():
        print(f"| {label} | {totals[m]}/{count} | {totals[m]/count:.2%} | {geometric_mean(times[m])/geometric_mean(times['liumq3090']):.2f}× |")
    print()
print("各任务与模型组合等权计算加速比，成功率按已完成局数合并。未满局数的结果为中途快照。闭环加速比以无引导 Ours 为分母。GradCEM 沿用作者主程序的 100/20/10 配置，按更新前排名选择更新后动作。各方法预算不同。")

print("\n## 原始 CEM 计时\n")
print("每组单独补测 4 局，仅用于计时。开环每组 4 次、闭环每组 28 次规划。历史成功率见补充表。P95 仅作描述，尤其是开环。\n")
print(report(base/"original-cem"/"timing-four-v1").split("\n", 4)[4].strip())
