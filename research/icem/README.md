# iCEM 和现有快速规划器怎么组合

[查看 DINO-WM × Push-T 的配对结果与逐局日志](../../results/2026-12-15/)

[Pinneri 等人在 CoRL 2020 提出的 iCEM](https://proceedings.mlr.press/v155/pinneri21a.html) 改进了交叉熵方法（CEM）。每轮在当前动作分布附近采样，用世界模型预测结果，按目标代价选出最好的几条动作序列，再据此更新分布。这些入选序列称为精英。iCEM 让相邻动作的扰动相关，保留一部分精英，并随轮次缩小候选池。

本仓库从 `research/icem` 的 `b2a8fa2` 引入[规划器](../../jepa-wms/evals/simu_env_planning/planning/planning/icem.py)、[参数](planner.yaml)、入口和测试。调度沿用仓库的空卡检查。旧日志中的 `fixed16`、`reuse12` 和 `spectrum` 是早期 Push-T 实验，不能当作这份实现的结果。

[独立评测的四种预算](profiles.md) 包括早期 3090 报告使用的 balanced。

## 两个入口

- 运行 `"$JEPAWM_PYTHON" jepa-wms/scripts/benchmark.py pusht dino-wm --planner icem` 使用发布模型与 iCEM。省略 `--planner` 时仍运行 CEM。
- 配对评测用 `--arms icem_ref`，沿用 Base 的 BF16 和 SDPA 设置。JEPA-WM 在 Push-T 和 MetaWorld 上分别按最多 150 和 100 条分块打分。原始搜索预算保持不变。

在 Push-T 上，`icem_ref` 从 300 条开始，每轮除以 1.25 后向下取整，最少 20 条。30 轮共给 1,742 条候选打分。每轮留 10 条精英，把其中 3 条连同分数带到下一轮。均值和标准差保留上轮的 10%，最后一轮把均值放入候选池，返回最优动作序列。MetaWorld 每次规划 15 轮，首轮规划共打分 1,442 次。之后把未执行的 3 条精英尾段补齐，在新观测下重新打分，每次共 1,445 次。新任务清空缓存。

## 配对消融

| 配置 | 主搜索每轮候选数 / 精英数 | 上轮精英如何使用 |
|---|---|---|
| `spectral300` | 300 / 10 | 只用来拟合分布 |
| `spectral300_reuse` | 300 / 10 | 再保留 3 条及其分数 |
| `taper5` | 前两轮 300 / 10，随后 150 / 5 | 只用来拟合分布 |
| `taper5_reuse` | 前两轮 300 / 10，随后 150 / 5 | 第 2 轮带入 3 条，之后每轮带入 1 条 |

四组共用 FP16 快速预测器、时间相关采样、Adam 精修和全宽冷重启。固定两种批大小便于预热编译。缩批时同步减少精英数，保持每 30 条选 1 条。窄版和闭环控制另有 `spectral150_reuse` 和 `guide_reuse`。

复用只发生在一次主搜索内。先给新候选打分，再把缓存并入分布更新与 Adam 起点选择。比如新一轮只有一条低代价方案，旧缓存还有两条，混排后前三都好，却不能证明本轮已经收敛。提前切换仍要求本轮新打分的第三名和本轮输入均值同时过线。缓存命中单记为 `cached_candidates`，不计入模型打分量。重启、重新观测或换任务都不会继承这些分数。

## 复现开发集

在仓库根目录加载评测环境后执行。每种方法用相同起点、目标和规划种子，轮换执行顺序。计时覆盖观测编码至动作回传，排除编译预热和模拟器回放。

```bash
R="$JEPAWM_LOGS/icem_$(date +%Y%m%d_%H%M%S)"
mkdir -p "$R/manifests"
CUDA_VISIBLE_DEVICES="" "$JEPAWM_PYTHON" experiments/manifests.py --out_dir "$R/manifests"
"$JEPAWM_PYTHON" experiments/ablation_study.py "$R" --workers 4 --model dino-wm \
  --splits dev21 --arms spectral300 icem_ref spectral300_reuse taper5 taper5_reuse
```
