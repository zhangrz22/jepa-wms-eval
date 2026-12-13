# 冻结世界模型规划加速的验收方案

先看执行成功率，再从质量过关的方法中选最快的一种。每个模型、每个任务分别判定。需要四组通用方法时，同一个配置要在四组都通过。只在部分组合通过的配置，报告适用范围。若无通用赢家，保留分组结果和失败原因。

## 评测范围

| 模型 | Push-T | MetaWorld |
|---|---|---|
| DINO-WM | `val96_seed1_r8` 与 `main96` 各 96 局，分开判定。另外 21 局做开发 | 发布任务 reach，48 局 |
| JEPA-WM | `val96_seed1_r8`，96 局 | 发布任务 reach-wall，48 局 |

两个 MetaWorld 任务难度不同，分别和各自的完整规划比较。不能用两行分数的差异推断哪一个模型更好。两份 Push-T 验证清单共用 21 条来源轨迹，不合并成 192 个独立样本。额外的 `train185` 来自模型训练分区，单列为压力测试。按轨迹第 0 帧的五维状态去重，排除仓库已有训练分区规划清单的轨迹编号。185 种初始状态中有 18 种未见于这些历史规划清单。

## 怎样计分

1. **对齐。** 使用各组发布权重和完整 CEM 预算，统一 BF16 和 SDPA。每局固定环境、目标和规划种子，轮换执行顺序。Push-T 每轮 300 条，共 30 轮。MetaWorld 每轮 300 条，共 15 轮，每局重规划 7 次。JEPA-WM 的完整规划按 150 条和 100 条分批评分，保留全部候选。
2. **质量。** Push-T 要求位置误差低于 20 且角度误差低于 20°。MetaWorld 使用最后一步的模拟器成功标记，另列中途是否成功。记录成功数、总局数、新增和丢失的局号。对同一局的成败差重采样 10,000 次，Push-T 按来源轨迹抽样，MetaWorld 按独立环境种子抽样。
3. **效率。** 预热后，在 `GC_Agent.act` 两端同步 CUDA。Push-T 计一局的一次规划，MetaWorld 累加该局所有重规划。计时包含当前观测编码，目标编码、环境运行和预热另计。主指标是逐局 Base 耗时除以候选耗时再取中位数。另报 P50、P95、全批总耗时比、峰值显存和候选数。不同设备的计时分开统计。
4. **门槛。** 沿用 Push-T 的项目标准，配对加速中位数至少 1.5 倍，成功率差的 95% 区间下界严格高于 −3 个百分点。本轮再要求成功数不低于 Base，并用相同标准检查迁移。成功数持平或上升但区间过宽时，标为证据不足。成功数降低时，列出实际损失。区间未校正多次比较，仅反映当前样本。
5. **选优。** 在全部指定清单通过的候选中，按各清单的最小配对加速倍数排序。通用候选固定为 `spectral96`、`spectral150`、`spectral300`、`no_restart`。原分支的高质量方法另作参照，[主对照](BRANCH_MERGE.md)对 `spectrum`、`reuse12`、`rescue` 的保守判据保持不变。通过 Base 门槛不代表已保住原分支的最高成功率。

## 方法与消融

在 30 个物理步上生成时序相关的候选动作，使用 FP16 快速预测器。第三名与输入均值的代价都降至首轮最小代价的 45% 以内时，允许提前交给多起点 Adam。其余停止条件沿用 v3.1。闭环时随剩余步数缩短采样时间轴，最后两次覆盖 25 步和 10 步。权重保持冻结。

| 要回答的问题 | 对照 |
|---|---|
| 用连贯动作探索是否有效 | `quick150` 与 `spectral150`。同宽度、同初始高斯随机数，停止轮数可变 |
| 精修和邻域检查各有多少贡献 | `no_adam` → `adam_only` → `no_restart`。三者均关掉重启，保持首段搜索一致 |
| 提前交给 Adam 能省多少时间 | `no_gate` 与 `spectral150`。前者仍保留原收缩和平台停止条件 |
| 第二次搜索值不值得 | `no_restart` 与 `spectral150`。重点对比净新增成功局、P95 和累计耗时 |
| 每轮需要多少候选 | 96 条留 3 条，150 条留 5 条，300 条留 10 条。宽度与精英数同时变化 |

开发集用来选对照。原两份验证清单都有过开发使用记录。主消融在 DINO-WM × Push-T 上做，其他三组保留完整 Base、历史方法、独立采样和四种融合候选。

## 复现入口

从仓库根执行。先按[合并记录](BRANCH_MERGE.md)准备 `R`、两份 Push-T 清单、开发清单和 `inputs.jsonl`。以下各轮使用新建输出目录，脚本只领取空闲的 RTX 5090。每轮先用单独的一局检查配置，再运行完整分片。单局检查不进入正式统计。

```bash
set -e
export JEPAWM_LOGS="$R"
P="$JEPAWM_PYTHON"
for task in reach reach-wall; do
  "$P" experiments/paired_eval_mw.py --mode manifest --task "$task" --num_episodes 48
done
for dest in ablation pusht_jepa reach wall; do
  mkdir "$R/$dest"
  cp -r "$R/manifests" "$R/$dest/"
done
cp "$R/inputs.jsonl" "$R/ablation/"
"$P" experiments/ablation_study.py "$R/ablation"
arms=(quick150 no_restart spectral150 spectral300 spectral96)
"$P" experiments/ablation_study.py "$R/pusht_jepa" --model jepa-wm --splits val96_seed1_r8 --arms base v31 "${arms[@]}"
"$P" experiments/ablation_study.py "$R/reach" --model dino-wm --splits mw_reach_ep48 --arms base warm "${arms[@]}"
"$P" experiments/ablation_study.py "$R/wall" --model jepa-wm --splits mw_reach_wall_ep48 --arms base warm "${arms[@]}"
```

每组保留完整配置、清单指纹、执行顺序、模型、框架、GPU、逐局动作哈希、耗时、环境回放结果和退出码。MetaWorld 另存每次重规划的种子、执行长度与实际候选数。必须核对清单覆盖、分片归属、退出码和逐局回放后，才能将结果列入正式表。

MetaWorld 的 100 步包含重置时的一步零动作。控制器分 7 次执行 99 步，前六次各 15 步，最后一次 9 步。末次规划可覆盖 10 步，环境按上限截断。

将主对照放在 `R`，其他实验按上面的子目录排放。以下命令使用 NumPy 从原始日志重算，输出离线看板 `index.html`、`acceptance.json`、`summary.csv` 和 `episodes.csv`。可用 `--partial` 预览已完成的清单。正式验收去掉该参数。

```bash
python experiments/acceptance.py --primary "$R" --ablation "$R/ablation" \
  --transfer "$R" --out "$R/report"
```
