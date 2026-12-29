# SPAR 研究历程与复核指南

复现论文描述时，用 `--planner spar`。研究自适应预算时，用 `--planner adaptive` 或早期配对脚本的 `--arms main`。三者的精度、候选宽度和重启条件不同。选定入口后，先看生成的配置，再解释成功率和延迟。

[方法与命令](../spar/) · [论文汇总与来源](../paper/) · [早期评测入口](../README.zh-CN.md) · [补充基线](BASELINE_SUPPLEMENT.md)

## 1. 为什么从缩短搜索转向精修

最初的 Push-T 实验把 CEM 从 30 轮减到 15 轮，速度约翻倍，96 局少成功 4 局。后续把两个问题分开测。

- **每次预测能省多少时间？** 让预测器只返回打分所需的末帧，减少诊断计算，保留候选数和轮数。[3090 初测](../research/optcem/PILOT.md)对比首轮精英集合、动作和成败。每种模型仅 4 局。论文用 CEM-Opt 控制这部分工程收益。
- **如何减少预测次数？** 先让相邻动作的扰动相关，提高整段轨迹朝同一方向移动的机会。短搜索结束后，精英均值可能混合两条不同路线。保留单条优质样本作为额外起点，能让梯度精修沿不同路线继续搜索。参见[动作频谱与位移](../research/mechanism/)和[同一批候选的决策回放](../research/paper/)。

[早期实验记录](archive/EXPERIMENTS.md)还保留了低频筛选、混合精度、精英边界复算、跨轮复用和选择性延伸预测等尝试。[阶段报告](archive/RESEARCH_REPORT.md)解释了为什么少算几步未必缩短实际延迟。重做这些实验时，必须同时看候选排序、执行成败和同步计时。

## 2. 三套协议如何对应

| 来源 | 入口与预算 | 证据 |
|---|---|---|
| 论文描述，3090 FP32 | `--planner spar`。每次尝试固定五轮，开环两模型均 300/10，Reach-Wall 均 150/5。均可冷重启一次 | [72 行论文表格](../paper/planning-results.csv)和[历史主表](archive/BASELINE_SNAPSHOT.md)。缺逐次日志，当前实现用于新评测 |
| 较早的 3090 研究 | `fixed-hybrid` 与 `adaptive`。开环 DINO-WM 用 300/10，JEPA-WM 用 150/5。自适应版会改变交接轮次 | [当时的草稿与分组结果](archive/ICML_DRAFT.md)、[初始尺度与热启动](../research/adaptive3090/SWEEP.md)。当时对照还包含无手部反馈的闭环实验 |
| 5090 配对验证 | `--arms main`。FP16 快速预测器，按模型选宽度，自适应交接，旧的闭环引导版禁用重启 | [方法](METHOD.md)、[验收规则](ACCEPTANCE.md)、[结果](MERGED_RESULTS.md)和[完整配对档案](../results/2026-12-14/) |

5090 的加速倍数取逐局耗时比的中位数。论文对八组各自的规划耗时中位数取几何均值，再算两种方法的比值。不能把不同卡、不同基线和不同统计量串乘。

### 3090 开环结果为何还需追溯

下表每格为成功局数（共 96 局）与单次规划中位秒数。前三个数值列分别来自[旧草稿表 1](archive/ICML_DRAFT.md)和[论文 CSV](../paper/planning-results.csv)。最后一列只表示两项汇总值同时相同。

| 任务和模型 | 旧 Fixed | 旧 Hybrid | 论文 SPAR | 数值一致 |
|---|---:|---:|---:|---|
| Push-T · DINO-WM | 71 · 16.85 | 72 · 19.62 | 72 · 19.62 | Hybrid |
| Push-T · JEPA-WM | 66 · 7.12 | 77 · 7.73 | 77 · 7.73 | Hybrid |
| PointMaze · DINO-WM | 93 · 16.76 | 91 · 25.31 | 93 · 16.76 | Fixed |
| PointMaze · JEPA-WM | 88 · 6.74 | 91 · 6.74 | 91 · 6.74 | Hybrid |
| Wall · DINO-WM | 87 · 16.65 | 83 · 17.16 | 87 · 16.65 | Fixed |
| Wall · JEPA-WM | 78 · 7.10 | 84 · 5.74 | 84 · 5.74 | Hybrid |

六组里有四组与旧 Hybrid 一致，两组与旧 Fixed 一致。旧 Hybrid 的 Push-T × JEPA-WM 用前 24 局选择初始尺度 0.8，这 24 局也计入了 96 局。论文写的是统一尺度 1。旧 Fixed 单独汇总为 483/576，旧 CEM-Opt 为 418/576，按六组中位耗时的几何均值计算，Fixed 比 CEM-Opt 快 6.71 倍。这个结果只适用于旧开环设置。

数值相同无法确定运行来源。核查原始任务时，优先找各组 YAML、运行标识、逐局记录和模型版本。用总 CEM 轮数减去重启的五轮，检查首轮搜索是否固定为五轮。再核对候选数、精英数、初始尺度、动作投影和反馈开关。若无法找回，请在同一环境重跑整组并另存，保留本表用于追溯。

- **Original CEM** 的开环成功率来自每组 96 局，计时来自另外 4 次调用。早期补充表的闭环也只计了 28 次，论文 CSV 的引导版每组是 336 次。不能相互补齐。
- **iCEM** 的旧稿采用 `balanced`，论文只写参考调度。Push-T × JEPA-WM 从 70/96 变为 58/96，Wall × DINO-WM 从 83/96 变为 77/96，对应耗时均未变。比较前先查[不同预算](../research/icem/profiles.md)、局号和判定规则。
- **成功率和延迟** 要分开解释。SPAR 与完整 SpecCEM 的平均成功率同为 85.16%，不同任务有得有失。iCEM 在四组 DINO-WM 上都更快，SPAR 在四组 JEPA-WM 上都更快。论文汇总无法证明逐局等价或统计非劣。

## 3. 曾经有希望、后来没有采用的方案

| 尝试 | 结果与复用建议 |
|---|---|
| [iCEM 缩批和精英复用](../results/2026-12-15/) | 5090 的 Push-T × DINO-WM 清单 A 上，缩批加复用快 1.244 倍，成功数从 75 降至 73。成功率差的区间为 −7.92 至 +3.33 个百分点。若优先保证成功率，应保留全宽对照 |
| [精修停步](../results/2026-12-15/progress/) | 同一规则让 JEPA-WM 在 96 局节时 6.66%，成败不变，DINO-WM 却少成功 4 局。跨模型结论需要独立验证 |
| [自适应重启](../results/2026-12-15/branches/) | 训练分区校准出 0.449759，在 730 条轨迹上与 0.45 决策一致。当前保留 0.45。中点停步使 JEPA-WM 在清单 A 少成功 2 局 |
| [十步改九步](../results/2026-12-15/branches/CUT9.md) | DINO-WM 在 42 个新起点成功 26 局，两次十步对照为 29 和 27 局。JEPA-WM 节时区间包含零。保留十步 |
| [梯度频谱](../research/adaptive_spectrum/)与[精英反馈](../research/adaptive_spectrum/ELITE.md) | 开发集中的代价改善未稳定转化为成功率。另一次 DINO-WM 96 局配对中，固定频谱 72 局成功，精英自适应 68 局，耗时 19.46 和 19.48 秒。保留固定频谱 |
| [MetaWorld 热启动与尺度](../research/adaptive3090/SWEEP.md) | 无引导 cold70 为 58/192，参照为 57/192。新增 39 局、丢失 38 局，耗时比约 1。只看净增会掩盖波动 |
| [COSTGRAD 诊断](../research/costgrad/DIAGNOSTICS.md) | Push-T × DINO-WM 的 128 个位置版本成功 0/96。增加位置后初始候选排序更接近完整模型。未完成的变体不替代主表，也不能由此确定零分原因 |
| [DemoProp](../research/demoprop/)、[GRASP](../research/grasp/)、[CEM-GD](../research/optcem/cem_gd.py) | 保留算法和测试。[补充表](BASELINE_SUPPLEMENT.md)列出 DemoProp、GRASP 的分母与中断状态。CEM-GD 只有可核查实现和预算测试。缺失值不能记成零 |

### 补回的 5090 记录

归档包含 360 组同轮实测、84 组九步复测和 9 条中断记录。三种方法在同轮的四项 CEM 摘要一致。跨轮核对发现 3 处首轮代价差异、2 处 Adam 初值差异及 2 处成败变化。严格模式在 DINO-WM 的 fresh84 第 33 局停止。归档模式只接受[已列出的差异](../results/2026-12-15/branches/cross_run_differences.json)，保留严格模式作为新实验默认检查。按[复核步骤](../results/2026-12-15/branches/REPRODUCE.md)重建汇总，禁止用跨轮样本替换同轮对照。

## 4. 合并来源

基础主线从 `de0765e` 快进至 `6a5c626`，保留早期提交和原始证据。下列分支按功能合入，保留各自的源提交。不同分支对同一评测器、动作执行函数和命令行的修改在统一入口协调。专用机器的排队脚本、私人路径和重复的启动器未复制到主线。旧分支仍可查阅。

| 源提交 | 合入内容或处理方式 |
|---|---|
| `6a5c626` | 快速预测器、自适应混合搜索、5090 配对工具与历史证据。见[早期合并记录](archive/BRANCH_MERGE.md) |
| `c2d9537` | CEM-Opt、MPPI、GradCEM、频谱对照、五轮消融、选择回放和旧报告 |
| `1fcfa2c` | 3090 自适应入口、初始尺度、闭环热启动和[机制分析](../research/mechanism/) |
| `344ffdb` | CEM-GD 的冷启动、跨次复用和线搜索。与 GradCEM 分开命名 |
| `5a527c2` | iCEM 多档预算。保留上面主线的分块打分与配对接口 |
| `03d0ca4` | COSTGRAD、全量和随机对照、排序诊断、[基线筛选记录](archive/JEPA_BASELINES.md) |
| `db2b567`、`f0604ce` | DemoProp 与 GRASP 实现和测试 |
| `2483eca` | 比较方案备忘。MPPI、iCEM 后续实际评测。Nevergrad、ToMe 的建议没有对应论文结果 |

[初始研究计划](archive/PAPER_PLAN_CN.md)、[5090 研究草稿](merged.pdf)与[3090 早期草稿](archive/ICML_DRAFT.md)保留当时的判断。最新版论文和海报的差异见[版本记录](../paper/#what-changed-between-versions)。
