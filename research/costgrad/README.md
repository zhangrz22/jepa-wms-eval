# COSTGRAD 公开权重实验

根据[原论文](https://arxiv.org/pdf/2610.10274v1)算法 1 和附录 B、K、L 独立实现。冻结现有模型，对照 Full、Random 和 COSTGRAD。未使用作者未公开的实现，未重训预测器。

## 方法

每次规划取最新观测的完整 16×16 网格，用归一化坐标下的零动作、零本体状态做一步预测。对视觉目标平方误差之和求输入梯度，按各位置梯度的平方范数取前 128 个位置。搜索仍使用真实本体状态，保留位置贯穿上下文、目标、候选和全部 CEM 迭代。下一次规划重新选择。Random 用独立 CPU 随机数流等量无放回抽样。

DINO-WM 按原位置查绝对位置向量，JEPA-WM 将原时空索引传给 RoPE。两者按压缩后帧宽生成因果掩码。COSTGRAD 首次计时前用两条全零动作序列检查全量 256 位置的预测与原路径逐元素接近，包括本体状态，容差 rtol=1e-4、atol=1e-5。

## 运行

按仓库 README 配好环境和数据。以下命令在仓库根目录执行，默认使用上一级共享数据目录及 jepa-wms Conda 环境。可以通过 JEPAWM_HOME、JEPAWM_DSET、JEPAWM_CKPT、DINOV2_LOCAL_REPO 指定路径。

```bash
conda activate jepa-wms
PYTHONPATH=jepa-wms python research/costgrad/test_selector.py
bash research/costgrad/run.sh pusht jepa-wm --selector costgrad --tokens 128 --smoke
bash research/costgrad/run.sh metaworld dino-wm --variant reach-wall --selector random
root="$HOME/world-model/logs/costgrad-paper"
python -u research/costgrad/dispatch.py "$root"
python research/costgrad/report.py "$root"
```

不传 --selector 使用原评测入口。--selector full 启用同口径计时。调度默认仅运行 COSTGRAD 十组。Full 和 Random 需要显式指定 --methods。每 15 秒检查 GPU，一张空闲 3090 运行一组，PointMaze 仅使用编号 0–7。支持 CUDA_VISIBLE_DEVICES。失败组记录 failed，其他组继续。进程退出后用同一目录重跑跳过 done，未完成的组从头开始。不同代码版本应使用独立目录。

## 协议与指标

| 任务 | 每模型局数 | CEM 轮数 | 每轮候选 | 最大预测步数 | 每次执行步数 |
|---|---:|---:|---:|---:|---:|
| Push-T、PointMaze、Wall | 96 | 30 | 300 | 6 | 6 |
| MetaWorld Reach、Reach-Wall | 48 | 15 | 300 | 6 | 3 |

沿用原 YAML 单种子和 0.1 本体误差权重。论文表 8 使用三个评测种子、每种子 96 局，未包含 Reach-Wall。本项目还扩展到 DINO-WM。一次复现实验不能推断跨种子等效性。

每组保留 run.log、配置、eval.csv 及 planning-0.jsonl。单次计时从当前观测编码到动作回到 CPU，含梯度探测、索引和 CEM，两端同步 CUDA。目标编码、环境执行、视频输出和首次一致性检查在计时外。显存为 PyTorch 峰值分配。附录 K 的 2.60 倍来自 H100 上 Wall 分项测试，口径不同。

报告按规划调用统计 p50/p95，按局号配对成功与失败，给出未校正的双侧精确 McNemar 检验。每组加速比为对应 Full 或 Random 的 p50 除以 COSTGRAD 的 p50。显著性不足不能证明成功率无损。

## 零成功率排查

原版用 128 个最高梯度位置。保留原版，另测两个变化，均不更改成功判据、种子或搜索预算。

- 增加空间上下文。Push-T × DINO-WM 用 --tokens 224，Reach-Wall × JEPA-WM 用 --tokens 192。
- 按论文附录 I 的 anchor mixing 使用 --tokens 128 --anchors 0.8。保留前 26 个位置，其余 102 个位置从剩余位置无放回抽样，使用独立生成器。此变体应单独标注。

在下列命令后追加 --diagnose --smoke，可在首个观测上比较选点策略。诊断不运行完整的对照评测。64 条共同动作序列用于比较完整代价和稀疏代价的 Spearman 排序相关性及前十重合数。oracle_rho 使用完整预测，只在打分时选点。masked_error 使用前四条动作比较压缩预测和在完整网格上屏蔽未选注意力键的预测，报告相对 L2 误差。单个观测的结果仅用于选择待测设置。正式运行时关闭诊断。

```bash
bash research/costgrad/run.sh pusht dino-wm --selector costgrad --tokens 224
bash research/costgrad/run.sh metaworld jepa-wm --variant reach-wall --selector costgrad --tokens 192
```

### 零成功率结果的报告口径

原始 K=128 独立复现中，Push-T × DINO-WM 为 0/96，Reach-Wall × JEPA-WM 为 0/48。Push-T 换卡同种子重跑仍为 0/96。Reach-Wall 重跑提前停止。四组专项适配实验也已提前停止，不纳入正式对比。

尚无证据确认实现错误导致零分。首个观测中，两组稀疏预测与完整预测的前十候选各重合五个，提示空间信息减少可能影响动作排序。该观察无法解释全部失败。若后续确认实现缺陷，应注明具体错误、影响范围及修正前后结果。

### 多观测排序检验

在单卡评测命令中增加 `--audit-ranks`，只处理每局初始观测，跳过 CEM 和环境执行。选择独立的新目录，分别对 pusht、metaworld --variant reach-wall 各运行两种模型。示例命令如下。

```bash
export JEPAWM_LOGS="$HOME/world-model/logs/rank-audit"
for model in dino-wm jepa-wm; do
    CUDA_VISIBLE_DEVICES=8 bash research/costgrad/run.sh pusht "$model" --selector costgrad --audit-ranks
    CUDA_VISIBLE_DEVICES=8 bash research/costgrad/run.sh metaworld "$model" --variant reach-wall --selector costgrad --audit-ranks
done
python research/costgrad/audit_report.py "$JEPAWM_LOGS"
```

每局用种子 123 加局号生成同一组 64 条候选动作，首条为零动作。在 K=128、240 下测相对于完整预测的排序相关性、前十重合数和仅打分稀疏化时的相关性。每组前四条动作另做注意力屏蔽参考检查。诊断对应初始候选池，未覆盖所有 CEM 更新和闭环重规划。K=240 保留了 93.75% 的位置，属于事后敏感性分析，单独报告，不替代论文原始 K=128 结果。

| 任务与模型 | 局数 | K=128 平均 Spearman | 仅在评分时保留 128 个位置 | K=240 平均 Spearman | 平均前十重合数 128 → 240 |
|---|---:|---:|---:|---:|---:|
| Push-T DINO-WM | 96 | 0.2984 | 0.9081 | 0.8897 | 3.25 → 7.89 |
| Push-T JEPA-WM | 96 | 0.8709 | 0.9398 | 0.9968 | 7.81 → 9.77 |
| Reach-Wall JEPA-WM | 48 | 0.8402 | 0.9737 | 0.9980 | 6.06 → 9.46 |
| Reach-Wall DINO-WM | 48 | 0.9554 | 0.9816 | 0.9985 | 8.19 → 9.77 |

在 K=128 下，零分组合的相关性在 Push-T 的 94/96 局及 Reach-Wall 的 45/48 局低于同任务另一模型。两组增加到 K=240 后，全部初始观测的相关性都提高。四组压缩预测与注意力屏蔽参考的最大相对误差为 1.76e-6。这支持稀疏预测改变动作排序的解释，未发现压缩计算错误。两种计算共享底层模型，不能由此排除所有实现差异。仅比较两个任务也不能把差异归因于架构本身。
