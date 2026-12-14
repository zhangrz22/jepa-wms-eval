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
