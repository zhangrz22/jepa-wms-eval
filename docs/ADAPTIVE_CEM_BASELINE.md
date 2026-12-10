# 冻结世界模型规划加速：保底基线记录与下一阶段计划

本文档记录在**冻结世界模型权重**条件下，Push-T × DINO-WM 规划加速的阶段性保底成果、实验诊断与下一步 5x–10x 冲刺方向。所有实验保持主分支与上游默认 YAML 未改动，新策略以显式变体放在 `experiments/` 下。

## 1. 验收标准与双口径基线

主评测采用 Push-T 96 局固定清单（`pusht_val96_seed1_r8.json`，21 条来源轨迹，奇偶局交替顺序，CUDA 同步计时 `GC_Agent.act`）：

1. 同局配对加速比中位数 `median_speedup >= 1.5x`（目标 `>= 2.0x`）。
2. 成功率差（新方法减完整 30 轮基线）按轨迹聚类的 95% Bootstrap 置信区间下界 `ci95_lo_pp > -3.0 pp`。

单卡 RTX 5090 存在两套对照口径：

| 基线口径 | 配置 | Push-T 单次规划参考延迟 | 峰值显存 | 说明 |
|---|---|---:|---:|---|
| 官方原始基线 | `FP32, use_sdpa=false, 30 轮 CEM` | ~78.7 s | 14.4 GB | Meta 发布默认配置 |
| 强工程基线 | `BF16, use_sdpa=true, 30 轮 CEM` | ~14.0 s（独占卡） | 3.4 GB | 仅开半精度与 SDPA，相对官方原始基线 **5.67x** |

## 2. 阶段性实验结果（Push-T × DINO-WM，强工程基线口径）

### 2.1 正式验证集 `val96`（96 局 / 21 轨迹）

| 变体 | 成功率 | 成功率差 | 95% 聚类 CI | 失/得局 | 配对中位加速 | 预测步数比 | 验收 |
|---|---:|---:|---:|---:|---:|---:|---|
| `baseline_30`（强工程基线） | 61/96 (63.54%) | 0.00 pp | `[0.00, 0.00]` | 0 / 0 | 1.00x | 1.00x | 基线 |
| `fixed_15`（固定 15 轮对照） | 61/96 (63.54%) | 0.00 pp | `[-2.88, +2.94]` | 1 / 1 | 2.00x | 2.00x | 通过（但官方 FP32 历史对照为 `-4.17 pp` 未过） |
| `ace_cem`（早期缩减 + 精英复用） | 61/96 (63.54%) | 0.00 pp | `[-5.98, +7.14]` | 6 / 6 | 2.76x | 2.68x | 未过 CI 下界 |
| **`a_es_std030`（保底方案：纯自适应早停）** | **62/96 (64.58%)** | **+1.04 pp** | **`[0.00, +3.13]`** | **1 / 2** | **2.16x** | **2.04x** | **全部通过** |

- 叠加 `BF16 + SDPA`（5.67x）与 `a_es_std030`（2.16x）后，相对官方原始 FP32 基线的端到端加速约 **12.2x**。
- `a_es_std030` 参数：`max_iters=30`, `skip_mean_unroll=true`, `fp32_objective=false`, `stop_mode="std_only"`, `std_tol=0.30`, `min_iters=8`, `patience=2`, `sample_mode="const"`。平均实际迭代 14.8 轮（p50 = 14 轮）。

### 2.2 关键机制发现（`dev21` 诊断与 `val96` 失败归因）

1. **为什么 `ace_cem` 成功率持平却未过置信区间**：核对 `val96` 逐局日志发现，6 局失败的 `final_elite_mean` 全部显著高于基线（`+0.036 ~ +0.268`），6 局反超中有 5 局显著低于基线（`-0.143 ~ -0.513`），全集有 16/96 局落入不同局部盆地。
2. **前 6 轮是盆地发现期**：`dev21` 逐轮重放显示，DINO-WM 成功率在第 1–6 轮从 `1/21` 跃升至 `13/21`。`ace_cem` 在 `decay_start_iter=2`（第 3 轮）就开始缩减 `N_t` 并引入 `keep_elites=3`，过早改变采样序列，放大了配对翻转方差（12 局翻转）。
3. **保盆地策略有效压低翻转**：`a_es_std030` 在停机前与 `baseline_30` 走完全相同的采样路径，将 `val96` 翻转总数从 12 压到 3（失 1 得 2），CI 下界收紧到 `0.00 pp`。
4. **开发集 `dev21` 同步验证的候选方案 B**：`B_bl6_n100_std030_cost`（前 6 轮锁定 `N=300`，第 6 轮后动态缩减至 `100` 并启用 `std_and_cost` 门控）在 `dev21` 上取得 `15/21`（`0` 失 `1` 得、`2.12x`、平均代价偏移仅 `0.0154`），可作为跨模型慢收敛任务备选。

### 2.3 已否决思路

- **中间 horizon 筛查（`h=3/4`）**：`dev21` 相关性分析表明仅在前 1–3 轮有效，第 5 轮起秩相关崩塌，实测掉分并增加翻转，已放弃。

## 3. 复现命令

```bash
# 1. 验证集单分片示例（4 卡按 0/4 .. 3/4 并行）
CUDA_VISIBLE_DEVICES=0 "$JEPAWM_PYTHON" -u experiments/paired_eval.py \
  --mode paired --model dino-wm \
  --manifest "$JEPAWM_LOGS/manifests/pusht_val96_seed1_r8.json" \
  --out_dir "$JEPAWM_LOGS/stage5_val96_pusht_dinowm_bf16_A_es_std030" \
  --shard 0/4 \
  --base_spec '{"preset":"baseline_30","dtype":"bf16","use_sdpa":true}' \
  --cand_spec '{"preset":"a_es_std030","dtype":"bf16","use_sdpa":true}'

# 2. 汇总 96 局与 21 轨迹聚类 95% CI
"$JEPAWM_PYTHON" experiments/paired_eval.py \
  --mode report \
  --out_dir "$JEPAWM_LOGS/stage5_val96_pusht_dinowm_bf16_A_es_std030" \
  --expected_n 96
```

## 4. 下一阶段：在强工程基线上冲刺 5x–10x

纯改 CEM 停机与采样数存在前期盆地探索下限（约 2.5x–3x）。下一阶段目标是在 `BF16 + SDPA` 强工程基线（14.0 s）基础上进一步叠加多层无训练加速，探索 **5x–10x**（单步压至 1.4–2.8 s）的可行上限，同时守住 `ci95_lo_pp > -3.0 pp`：

1. **一阶梯度精修 / 混合优化**：少量 CEM 轮次筛选 Top-K 盆地后，直接通过冻结世界模型反向传播执行多起点 Adam/L-BFGS 动作精修。
2. **模型推理与编译加速**：`torch.compile`、CUDA Graph、静态缓冲复用与 RTX 5090 原生 FP8 推理。
3. **视觉 Token 缩减（无训练）**：在 `ViTPredictor` 中验证背景静态 patch 剪枝或 Token Merging（ToMe），先在 `dev21` 验收精英重合率与延迟。
4. **Rollout 前缀复用与多保真采样**：共享初始上下文注意力的 K/V 计算，评估树状分支采样与低方差准蒙特卡洛采样（Sobol / iCEM）。
