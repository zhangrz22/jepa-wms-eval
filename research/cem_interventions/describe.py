import argparse
from pathlib import Path
import json
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

LABELS={"dense":"完整300","early":"前置完整","late":"后置完整","uniform":"均摊140","icem":"iCEM 风格","adaptive":"探针自适应"}
COMBOS={"pt":"Push-T × DINO-WM","jepa":"Push-T × JEPA-WM","maze":"PointMaze × DINO-WM"}
def report(root):
    s=pd.read_csv(root/"summary.csv").set_index(["combo","method"])
    c=pd.read_csv(root/"contrasts.csv").set_index(["combo","a","b"])
    replay=pd.read_csv(root/"replay.csv")
    drift=pd.read_csv(root/"mean_drift.csv")
    probes=pd.read_csv(root/"adaptive_rounds.csv")
    raw=pd.read_csv(root/"paired.csv")
    rp=replay.pivot(index=["task","round"],columns="method",values="success")
    pp=replay.pivot(index=["task","round"],columns="method",values="position")
    dynamics=[]
    for m in sorted(set(replay.method)-{"dense"}):
        end=int(m.split("_")[1])+4
        for h in sorted({0,1,3,5,30-end}):
            r=end+h
            win=rp.xs(r,level="round")
            dis=pp.xs(r,level="round")
            dynamics.append(dict(method=m,post_full_rounds=h,round=r,success=int(win[m].sum()),refsuccess=int(win.dense.sum()),
                                lost=int(((win.dense==1)&(win[m]==0)).sum()),gain=int(((win.dense==0)&(win[m]==1)).sum()),
                                mean_pos_gap=(dis[m]-dis.dense).mean(),
                                median_action_rms=drift.query("combo=='pt' and method==@m and round==@r").action_rms.median()))
    dyn=pd.DataFrame(dynamics);dyn.to_csv(root/"recovery.csv",index=False)
    goal=all((s.loc[(k,"adaptive"),"successes"]>s.loc[(k,"early"),"successes"] if k=="pt" else
              s.loc[(k,"adaptive"),"successes"]>=s.loc[(k,"early"),"successes"]) and
             s.loc[(k,"adaptive"),"p50"]<=1.1*s.loc[(k,"early"),"p50"] for k in COMBOS)
    lines=["# 固定窗口干预、规划器对照与迁移评测","",
       "冻结全部权重、保持 30 轮 CEM。20 个独立训练片段用于 Push-T × DINO-WM；同一清单前 10 个片段用于 Push-T × JEPA-WM；PointMaze 通过官方随机状态采样器生成 10 个独立起点与目标。每个组合内按任务使用相同物理卡、初始与目标图像哈希、动作采样初始种子。每种方法独立推进后续搜索；只按任务作配对推断。","",
       "## 仅压缩五轮后的影响","",
       "| 压缩轮次 | 低预算轮精英数 | 最终成功 /20 | 相对完整基线挽回 / 丢失 | 最终位置误差中位 | 动作 RMS 偏离中位 |","|---|---:|---:|---:|---:|---:|"]
    for m in ["dense","window_1","window_6","window_11","window_21","window_1_ratio","window_21_ratio"]:
        row=s.loc["pt",m]
        if m=="dense":
            gain=loss=0;label="全程完整"
        else:
            con=c.loc["pt",m,"dense"];gain=int(con.gains);loss=int(con.losses)
            start=int(m.split("_")[1]);label=f"{start}–{start+4}"
        rms=drift.query("combo=='pt' and method==@m and round==30").action_rms.median()
        lines.append(f"| {label} | {2 if m.endswith('ratio') else 10} | {int(row.successes)} | {gain} / {loss} | {row.median_position_error:.2f} | {rms:.3f} |")
    lines+=["","完整基线精算 9000 条；各窗口均为 7800 条（5 轮 × 60，其余 25 轮 × 300）。窗口内继续抽取全量 300 个动作，随机选 60 条精算。两精英对照保持 10/300 = 2/60 的精英比例；精英均值和标准差的样本数也随之变化。对恢复的解释需结合窗口后的剩余轮数；明细另给每个窗口结束后 0、1、3、5 轮的等恢复长度比较。","",
      "## 相同预算的真实规划","",
      "| 任务 | 策略 | 成功 | p50 秒 | p95 秒 | 相对完整加速 |","|---|---|---:|---:|---:|---:|"]
    for key,label in COMBOS.items():
        for m,n in LABELS.items():
            r=s.loc[key,m]
            lines.append(f"| {label} | {n} | {int(r.successes)}/{int(r.n)} | {r.p50:.2f} | {r.p95:.2f} | {r.speedup:.2f}× |")
    lines+=["","前置、后置、均摊、自适应和 iCEM 风格均精算 4200 条，加上各组共有的 30 次均值诊断。延迟为预热后、目标编码结束后，同步的控制器设置和一次 agent.act 墙钟时间；不含模型加载与模拟器执行。不同模型之间的延迟不作同架构推断。","",
       "## 配对效果与样本不确定性","",
       "| 组合 | 方法减对照 | 净差（百分点） | 挽回 / 丢失 | 95% 配对任务 bootstrap 区间（百分点） |","|---|---|---:|---:|---:|"]
    for (k,a,b),r in c.iterrows():
        if k=="pt" and a.startswith("window") and b=="dense":continue
        lines.append(f"| {COMBOS[k]} | {a} − {b} | {100*r.delta:+.1f} | {int(r.gains)} / {int(r.losses)} | [{100*r.lo:+.1f}, {100*r.hi:+.1f}] |")
    lines+=["","区间基于 50,000 次按任务有放回重采样，种子 20261209，均为逐对照的描述性区间，未作多重校正。零翻转时区间会退化，不能证明总体等效。一个开发任务分别占 5 或 10 个百分点。","",
       "## 自适应及 iCEM 对照","",
       "自适应先评估 60 条候选，分成两组，各取代价最低的 3 条，比较按当前提议标准差归一化的均值差。差异 RMS 超过 0.85 时补齐本轮 300 条；强制分配保证第 1–29 轮恰有 10 个全量轮，第 30 轮保持低预算。探针拆成两批前向，实测延迟包含其代价。"]
    for k in COMBOS:
        v=probes.query("combo==@k").early_full
        lines.append(f"- {COMBOS[k]} 的前 10 轮实际分到 {v.mean():.2f} 个完整轮（任务范围 {int(v.min())}–{int(v.max())}）。")
    lines+=["",f"自适应的预设升级门槛：{'达到' if goal else '未达到'}。门槛要求主任务严格优于固定前置、两组迁移成功总数均不低于前置，并且各组中位延迟不高于前置的 110%。","",
       "iCEM 风格实现对 30 个物理子动作施加 PSD 指数 2 的有色噪声、种群递减、精英复用和均值/std 平滑，并返回最终精算的最佳动作序列。为了保持同样 4200 条精算，重复精英计入本轮查询。原版会利用已存精英的评估结果、按环境边界截断、最终使用最佳轨迹第一个动作，可在重规划时平移精英。这里沿用 JEPA-WMs 原动作空间和整段开环执行，不能视为逐行复现或经过调参的最优 iCEM。 [作者实现](https://github.com/martius-lab/iCEM/blob/98c1c1fe2bfc94a87e4658b6c793f4e81bc30203/icem/controllers/icem.py)","",
       "[方案](PROTOCOL.md) · [逐任务配对](paired.csv) · [全部对照](contrasts.csv) · [物理重放](replay.csv) · [恢复曲线数据](recovery.csv) · [阶段查询](mean_drift.csv) · [图](study.png)"]
    (root/"REPORT.md").write_text("\n".join(lines)+"\n")
    (root/"gate.json").write_text(json.dumps({"advance_adaptive":bool(goal)}))
    fig,axs=plt.subplots(1,3,figsize=(14,4),layout="constrained")
    for m in ["dense","window_1","window_6","window_11","window_21"]:
        vals=replay.query("method==@m").groupby("round").success.mean()
        axs[0].plot(vals.index,vals.values,label=m)
    axs[0].set(xlabel="CEM round",ylabel="Success fraction (20 tasks)",title="Physical replay of current action mean")
    axs[0].legend(fontsize=7)
    for m in ["window_1","window_21","window_1_ratio","window_21_ratio"]:
        vals=drift.query("combo=='pt' and method==@m").groupby("round").action_rms.median()
        axs[1].plot(vals.index,vals.values,label=m)
    axs[1].set(xlabel="CEM round",ylabel="Median RMS action change vs full",title="Persistence after intervention");axs[1].legend(fontsize=7)
    for m in LABELS:
        yy=[s.loc[k,m].successes/s.loc[k,m].n for k in COMBOS]
        axs[2].plot(range(3),yy,marker="o",label=m)
    axs[2].set(xticks=[0,1,2],xticklabels=["Push-T/DINO","Push-T/JEPA","Maze/DINO"],ylabel="Success fraction",title="Matched search budgets")
    axs[2].legend(fontsize=7)
    fig.savefig(root/"study.png",dpi=170)
if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("output",type=Path);report(p.parse_args().output)
