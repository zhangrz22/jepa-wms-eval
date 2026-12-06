from pathlib import Path
import argparse
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from describe import COMBOS,LABELS

def render(root):
    summary=pd.read_csv(root/"summary.csv")
    contrasts=pd.read_csv(root/"contrasts.csv")
    paired=pd.read_csv(root/"paired.csv")
    labels={**LABELS,"window_1":"第1–5轮压缩","window_21":"第21–25轮压缩","window_1_ratio":"第1–5轮压缩，2精英"}
    lines=["# 42 个保留任务的独立复测","",
        "每个组合同一批 42 局逐一配对。Push-T 的 42 个片段均衡来自 21 条验证轨迹，与既有两份验证清单的轨迹/起点组合都不同，窗口之间仍可重叠。PointMaze 的 42 组起点和目标由官方随机状态采样器生成，使用与开发集不同的种子。不同领域的成功率不合并。","",
        "| 组合 | 方法 | 成功 | p50（秒） | p95（秒） | 配对加速 |","|---|---|---:|---:|---:|---:|"]
    for _,r in summary.iterrows():
        lines.append(f"| {COMBOS[r.combo]} | {labels[r.method]} | {r.success}/42 | {r.p50:.2f} | {r.p95:.2f} | {r.speed:.2f}× |")
    lines+=["","| 组合 | 方法减对照 | 成功率差（百分点） | 挽回 / 丢失 | 95% 区间（百分点） |","|---|---|---:|---:|---:|"]
    for _,r in contrasts.iterrows():
        lines.append(f"| {COMBOS[r.combo]} | {labels[r.a]} − {labels[r.b]} | {100*r.delta:+.2f} | {int(r.gain)} / {int(r.loss)} | [{100*r.lo:+.2f}, {100*r.hi:+.2f}] |")
    lines+=["","## 判据与解释","",
       "区间基于 50,000 次配对重采样，Push-T 以来源轨迹为单位，PointMaze 以种子对应的任务为单位，种子 20261210。主要迁移比较另报告整个配对簇共同交换方法标签的双侧精确符号翻转检验，并对两个迁移域作 Holm 校正。其他区间为描述性结果。零翻转的退化区间不能证明总体等效。"]
    for _,r in contrasts.query("a=='early' and b=='late'").iterrows():
        lines.append(f"- {COMBOS[r.combo]} 前置对后置：配对标签置换 p={r.p:.4f}，Holm 校正 p={r.holm_p:.4f}。")
    row=contrasts.query("a=='window_21' and b=='window_1'").iloc[0]
    lines.append(f"- Push-T × DINO-WM 在相同五轮压缩预算下，晚窗减早窗的成功率差为 {100*row.delta:+.2f} 个百分点，区间 [{100*row.lo:+.2f}, {100*row.hi:+.2f}]，精确配对标签置换 p={row.p:.4f}。")
    for _,r in contrasts.query("a=='icem' and b=='early'").iterrows():
        lines.append(f"- {COMBOS[r.combo]} 中改为 iCEM 风格的配对速度比（前置延迟 / iCEM 延迟）为 {r.speedup:.3f}。各方法均以 4200 条完整评分为约束，计时包含采样与更新，不能把等预算直接视为等延迟。")
    lines+=["","[预设方案](../TRANSFER_PROTOCOL.md) · [逐局数据](paired.csv) · [配对区间与检验](contrasts.csv) · [图](validation.png)"]
    (root/"REPORT.md").write_text("\n".join(lines)+"\n")
    fig,axes=plt.subplots(1,3,figsize=(12.8,3.6),layout="constrained")
    for (k,n),ax in zip(COMBOS.items(),axes):
        sub=summary[summary.combo==k].sort_values("p50")
        names=sub.method
        bars=ax.barh(np.arange(len(sub)),sub.p50,color=["#2a7889" if a=="icem" else "#a1b9bb" for a in names])
        ax.set(yticks=np.arange(len(sub)),yticklabels=names,title=k,xlabel="Median synchronized planning time (s)",xlim=(0,sub.p50.max()*1.28))
        for b,success in zip(bars,sub.success):
            ax.text(b.get_width()+1,b.get_y()+b.get_height()/2,f"{success}/42",va="center",fontsize=9)
    fig.savefig(root/"validation.png",dpi=180)
if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("root",type=Path);render(p.parse_args().root)
