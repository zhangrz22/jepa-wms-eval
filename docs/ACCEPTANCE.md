> 历史研究记录。文中的主方法、基线和命令沿用当时的定义。最终 SPAR 设置见[方法说明](../spar/)，版本差异见[研究历程](RESEARCH_HISTORY.md)。

# 冻结世界模型规划加速的验收方案

先看执行成功率，再从质量过关的方法中选最快的一种。每个模型、每个任务分别判定。需要四组通用方法时，同一个配置要在四组都通过。只在部分组合通过的配置，报告适用范围。若无通用赢家，保留分组结果和失败原因。[实测总结](MERGED_RESULTS.md)将四种预选配置和后续到达任务控制器分开列出。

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
5. **选优。** 在全部指定清单通过的候选中，按各清单的最小配对加速倍数排序。通用候选固定为 `spectral96`、`spectral150`、`spectral300`、`no_restart`。原分支的高质量方法另作参照，[主对照](archive/BRANCH_MERGE.md)对 `spectrum`、`reuse12`、`rescue` 的保守判据保持不变。通过 Base 门槛不代表已保住原分支的最高成功率。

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

从仓库根执行。先按[合并记录](archive/BRANCH_MERGE.md)准备 `R`、两份 Push-T 清单、开发清单和 `inputs.jsonl`。以下各轮使用新建输出目录，脚本只领取空闲的 RTX 5090。每轮先用单独的一局检查配置，再运行完整分片。单局检查不进入正式统计。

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

## 补充实验

在首份 96 局消融尚未跑完时，宽版表现更好。因此补测每轮 300 条的组件贡献，并测试 `taper`。它只将首段搜索从第三轮起的候选数减到 150，始终保留 10 条精英，重启仍按每轮 300 条执行。这组属于观察结果后追加的研究，不参与四组通用方法的排名。

```bash
mkdir "$R/wide" "$R/stress"
cp -r "$R/manifests" "$R/inputs.jsonl" "$R/wide/"
"$P" experiments/ablation_study.py "$R/wide" --workers 4 --splits val96_seed1_r8 main96 \
  --arms base quick3 wide_no_adam wide_adam_only wide_no_restart wide_no_gate spectral300 taper
CUDA_VISIBLE_DEVICES="" "$P" experiments/manifests.py --train185
cp -r "$R/manifests" "$R/stress/"
CUDA_VISIBLE_DEVICES="" "$P" experiments/verify_main_inputs.py --train185 --out "$R/stress/train_inputs.jsonl"
"$P" experiments/ablation_study.py "$R/stress" --workers 4 --splits train185 \
  --arms base spectrum reuse12 rescue spectral150 spectral300 spectral96 no_restart
python experiments/acceptance.py --primary "$R" --ablation "$R/ablation" --transfer "$R" \
  --wide "$R/wide" --stress "$R/stress" --out "$R/report"
```

本轮主对照使用 1 个分片，窄版消融与迁移使用 3 个分片，宽版和压力测试使用 `--workers 4`。分片决定卡内运行顺序。每条清单内的种子固定。AMD 复测使用原主对照代码和同一份输入，方法依次为 `base rescue spectral150 spectral300 quick150`，开发集分为 7 片，两份验证清单各分 8 片。对 AMD 独立产物使用汇总参数 `--amd`。

AMD 另设 `base grad1 grad1024` 配对诊断。后两项均采用 `spectral300`，仅改变反向传播的损失缩放倍数。在梯度裁剪与 Adam 更新之前除回同一倍数，主搜索与重启使用相同设置。记录第一次动作梯度的范数和零元素比例，核对两路 CEM 最佳代价与精修开始时的代价。两份清单各 8 片，使用 `--grad` 汇总。该数值诊断不改变四组主评测的配置。

### MetaWorld 靠近目标时减速

在 reach 已完成的前 41 局中，`no_restart` 有 37 局曾达到目标，终局仅 14 局成功。为验证过冲是否影响终局表现，增加两组配对实验。每局照常调用 7 次世界模型规划。每次取发布配置 `rgb_state` 已提供的手部三维位置，计算它与目标观测中手部位置的距离 d。距离小于初始距离的一半时，先把规划器输出的三维平移指令还原到环境单位并裁到合法区间，再乘以两倍的当前距离与初始距离之比。保持夹爪指令不变。若初始距离为零，仅在当前距离也为零时停止平移。计时覆盖该处理。控制器不读取模拟器的成功标记、奖励或专家动作。

`damp_spectral` 以 `no_restart` 为对照，`damp_iid` 以 `quick150` 为对照。两者同时与重测的 Base 比较。这个改动只适用于两项到达任务，不进入原四组候选排名。以下命令使用新的输出目录。汇总时增加 `--damping "$R/damping"`。

```bash
mkdir -p "$R/damping/reach" "$R/damping/wall"
for name in reach wall; do cp -r "$R/manifests" "$R/damping/$name/"; done
controls=(base no_restart damp_spectral quick150 damp_iid)
"$P" experiments/ablation_study.py "$R/damping/reach" --workers 4 --model dino-wm \
  --splits mw_reach_ep48 --arms "${controls[@]}"
"$P" experiments/ablation_study.py "$R/damping/wall" --workers 4 --model jepa-wm \
  --splits mw_reach_wall_ep48 --arms "${controls[@]}"
```

### MetaWorld 近目标方向反馈

看到 reach 的减速结果后，补测 `guide_spectral`。以关闭重启的 `spectral150` 为原始对照，再加入只减速的一组。近目标时，把纯减速中的零平移替换成朝向目标的位置反馈。记目标手部位置减当前位置为 e，初始距离为 d₀。仅当当前距离小于 d₀ 的一半时，把环境单位下的规划平移裁到合法区间得到 u，令 g 为当前距离与 d₀ 比值的两倍。执行 g·u + (1−g)·2e/d₀。初始距离为零时沿用纯减速处理。全部处理计时，所有方法仍按原计划执行七轮规划。此项利用手部坐标与平移动作方向对应的任务知识，不能直接迁移到 Push-T，也不改变原四组排名。

```bash
mkdir -p "$R/feedback/reach" "$R/feedback/wall"
for name in reach wall; do cp -r "$R/manifests" "$R/feedback/$name/"; done
controls=(base no_restart damp_spectral guide_spectral)
"$P" experiments/ablation_study.py "$R/feedback/reach" --workers 4 --model dino-wm \
  --splits mw_reach_ep48 --arms "${controls[@]}"
"$P" experiments/ablation_study.py "$R/feedback/wall" --workers 4 --model jepa-wm \
  --splits mw_reach_wall_ep48 --arms "${controls[@]}"
python experiments/acceptance.py --primary "$R" --ablation "$R/ablation" --transfer "$R" \
  --wide "$R/wide" --stress "$R/stress" --amd "$R/amd" --grad "$R/grad" \
  --damping "$R/damping" --feedback "$R/feedback" --out "$R/report"
```
