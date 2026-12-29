> 历史研究记录。文中的主方法、基线和命令沿用当时的定义。最终 SPAR 设置见[方法说明](../research/optcem/)，版本差异见[研究历程](RESEARCH_HISTORY.md)。

# 冻结世界模型规划加速：验证结果与技术记录

本文档记录在**冻结世界模型权重**条件下，Push-T 与 MetaWorld 规划加速的正式验证结果、关键机制与复现命令。所有改动保持主分支与上游默认 YAML 不变，新策略全部以显式 opt-in 方式放在 `experiments/` 下。

## 1. 验收标准与双口径基线

Push-T 主评测使用 96 局固定清单（`pusht_val96_seed1_r8.json`，21 条来源轨迹，奇偶局交替顺序，CUDA 同步计时 `GC_Agent.act`）：

1. 同局配对加速比中位数 `median_speedup >= 1.5x`（加速目标 `>= 5.0x`）。
2. 成功率差（候选减完整 30 轮基线）的 21 轨迹聚类 95% Bootstrap 置信区间下界 `ci95_lo_pp > -3.0 pp`。

单卡 RTX 5090 存在两套对照口径（以下实测含官方 FP32 同卡 8 局锚点与全量 `BF16+SDPA` 强基线）：

| 基线口径 | 配置 | Push-T 单次规划参考延迟 | 峰值显存 | 说明 |
|---|---|---:|---:|---|
| 官方原始基线（DINO-WM） | `FP32, use_sdpa=false, 30 轮 CEM` | ~78.7 s（独占）/ ~182.7 s（共享负载） | 14.4 GB | 上游默认配置 |
| 强工程基线（DINO-WM） | `BF16, use_sdpa=true, 30 轮 CEM` | ~14.0 s（独占）/ ~28.9 s（共享负载） | 3.4 GB | 半精度 + SDPA |
| 官方原始基线（JEPA-WM） | `FP32, use_sdpa=false, 30 轮 CEM` | ~170.3 s（共享负载，`chunk=150`） | 8.8 GB | 上游默认配置 |
| 强工程基线（JEPA-WM） | `BF16, use_sdpa=true, 30 轮 CEM` | ~105.6 s（共享负载，`chunk=150`） | 8.5 GB | 半精度 + SDPA |

## 2. 跨架构 × 跨场景 × 双口径总览

### 2.1 Push-T 正式验证（`val96`, 96 局 / 21 轨迹）

| 模型 | 变体 | 成功率（候选 vs 基线） | 差值 / 95% 聚类 CI | 相对 `BF16+SDPA` 加速 | 相对官方 `FP32` 加速（8 局同卡锚点） | 峰值显存 | 结论 |
|---|---|---:|---|---:|---|---:|---|
| **DINO-WM** | **`fp16_v31_K8_S10_restart`** | **64/96 (66.7%)** vs 61/96 (63.5%) | **`+3.13 pp` `[-2.56, +8.82]`** (`4 失 / 7 得`) | **`4.81x` 中位（`4.89x` 均值）** | **`26.70x` 中位（`29.95x` 均值）** | `5.14 GB` | **全部通过（已锁定冠军）** |
| JEPA-WM | `fp16_fast_a_es_std030` | **62/96 (64.6%)** vs 61/96 (63.5%) | `+1.04 pp` `[-4.44, +6.38]`* (`5 失 / 6 得`) | **`16.35x` 中位（`16.69x` 均值）** | **`28.68x` 中位**（`p50 = 5.89s`） | **`3.08 GB`**（基线 `8.55`） | 成功率高于基线，CI 受 FP16/BF16 分支影响 |
| JEPA-WM | `fp16_v31_K8_S10_restart` | **62/96 (64.6%)** vs 61/96 (63.5%) | `+1.04 pp` `[-6.41, +8.41]`* (`8 失 / 9 得`) | **`22.24x` 中位（`21.93x` 均值）** | 全 8 局中位 **`19.28x`**（均值 `25.21x`）；稳态 `ep4..7` **`36.99x`**（最高 `53.7x`） | **`3.09 GB`**（基线 `8.51`） | 零调参迁移，延迟 `106.4s -> 4.82s` |

> *注（`JEPA-WM` `ep_id=72` 精度归因）：在 `ep_id=0 (B=8)` 探针中，`fast_fp16` 相对 `orig_fp32` 的前向平均误差为 `0.000345`，比 7-bit `orig_bf16`（`0.002441`）精确 **7.1 倍**。在 `ep_id=72` 上，`orig_fp32` 真值为 `succ=0 (124.7 px, cost=0.3176)`，`fast_fp16` 复现至 `1.3 px / 0.1°`（`succ=0, 126.0 px`），而 `orig_bf16` 仅因舍入噪声偶然落入成功盆地（`succ=1, 2.6 px`）。因此 `JEPA-WM val96` 上两个 FP16 变体虽然均比 `BF16` 基线高 `+1.04 pp` 且共享 5/6 得局与 3/5 失局，但相对 `BF16` 基线存在对称的 FP16-vs-BF16 盆地互换，导致聚类 CI 偏宽。*

### 2.2 MetaWorld 闭环正式验证（48 局 / 336 次重规划，对照 `baseline_15 BF16+SDPA`）

| 任务 × 模型 | 变体 | 末步成功率（候选 vs 基线） | 过程达标 `any_step` | 平均奖励 / 末态距离 | 整局配对加速 | 热重规划配对加速 | 峰值显存 |
|---|---|---:|---:|---|---:|---:|---:|
| **`mw-reach-wall` × JEPA-WM (48 局)** | `mw_fp16_hybrid_warm_K8_S8` | 10/48 (20.8%) vs 14/48 (29.2%) (`-8.33 pp`, `CI [-25.0, +8.33]`, `11 失 / 7 得`) | 19/48 (39.6%) vs 21/48 (43.8%) | 奖励 `551.2` vs `555.2`；距离 **`0.687`** vs `0.726` | **`17.69x` 中位（`17.12x` 均值；稳态 `ep4..47` `17.96x`）** | **`19.48x`**（`2.82s` vs `53.01s`） | **`3.03 GB`**（基线 `5.81`） |
| **`mw-reach` × DINO-WM (48 局)** | `mw_fp16_hybrid_warm_K8_S8` | **20/48 (41.7%)** vs 19/48 (39.6%) (`+2.08 pp`, `CI [-16.7, +20.8]`, `10 失 / 11 得`) | **46/48 (95.8%)** vs 40/48 (83.3%) (`+12.50 pp`) | 奖励 **`778.7`** vs `763.8`；距离 **`0.301`** vs `0.364` | **`3.60x` 中位（`3.65x` 均值）** | **`4.28x`**（`3.26s` vs `12.58s`） | `5.09 GB`（基线 `3.85`） |

- **12 局开发对照补充（纯早停 `mw_fp16_fast_a_es_warm` vs 混合 `mw_fp16_hybrid_warm_K8_S8`）**：
  - `mw-reach-wall × JEPA-WM`（12 局）：`mw_fp16_fast_a_es_warm` 达到 `2/12 vs 1/12`（奖励 `505.5 vs 476.4`），整局中位 `7.90x`（热重规划 `8.38x`）；`mw_fp16_hybrid_warm_K8_S8` 达到 `4/12 vs 1/12`（奖励 `522.8 vs 476.4`），全 12 局整局中位 `12.40x`（`replan_paired = 17.95x`，`replan_warm = 18.48x`，稳态 `ep4..11 = 18.71x`）。
  - `mw-reach × DINO-WM`（12 局）：`mw_fp16_fast_a_es_warm` 达到 `5/12 == 5/12`（奖励 `788.3 vs 777.8`），整局中位 `1.81x`（热重规划 `1.96x`）；`mw_fp16_hybrid_warm_K8_S8` 达到 `4/12 vs 5/12`（`any_step 11/12 vs 10/12`，奖励 `781.5 vs 777.8`），整局中位 `3.71x`（热重规划 `4.41x`）。

## 3. Push-T × DINO-WM `val96` 完整消融对照

| 变体 | 成功率 | 成功率差 | 95% 聚类 CI | 失/得局 | 配对中位加速 | 预测步数比 | 验收 |
|---|---:|---:|---:|---:|---:|---:|---|
| `baseline_30`（强工程基线） | 61/96 (63.54%) | 0.00 pp | `[0.00, 0.00]` | 0 / 0 | 1.00x | 1.00x | 基线 |
| `fixed_15`（固定 15 轮对照） | 61/96 (63.54%) | 0.00 pp | `[-2.88, +2.94]` | 1 / 1 | 2.00x | 2.00x | 通过（但官方 FP32 历史对照 `-4.17 pp` 未过） |
| `ace_cem`（早期缩减 + 精英复用） | 61/96 (63.54%) | 0.00 pp | `[-5.98, +7.14]` | 6 / 6 | 2.76x | 2.68x | 未过 CI 下界 |
| `a_es_std030`（里程碑 1：纯自适应早停） | 62/96 (64.58%) | +1.04 pp | `[0.00, +3.13]` | 1 / 2 | 2.16x | 2.04x | 全部通过 |
| `fast_bl_std055_n96_std030`（二段缩容 `N=96`） | 58/96 (60.42%) | -3.13 pp | `[-8.79, +2.08]` | 6 / 3 | 4.88x | 2.87x | 未过 |
| `bf16_v2_std055_K8_S10`（BF16 混合优化） | 59/96 (61.46%) | -2.08 pp | `[-8.16, +3.23]` | 4 / 2 | 5.25x | 3.31x | 未过（BF16 梯度噪与孤立尖峰） |
| `fp8_a_es_std030`（静态 FP8 + 自适应早停） | 61/96 (63.54%) | 0.00 pp | `[-8.82, +8.75]` | 8 / 8 | 4.96x | 2.07x | 未过（早期盆地跳变） |
| `fp8_hybrid_C5_triLR`（FP8 + 固定 5 轮混合） | 53/96 (55.21%) | -8.33 pp | `[-15.00, -2.08]` | 11 / 3 | 9.09x | 5.19x | 未过 |
| `fp16_v32_post6_n160_fp8rst`（第 6 轮缩容 + FP8 重启） | 60/96 (62.50%) | -1.04 pp | `[-6.25, +4.65]` | 7 / 6 | 5.58x | 3.20x | 未过（缩容丢晚收敛局且 FP8 重启 0/3） |
| **`fp16_v31_K8_S10_restart`（已锁定冠军）** | **64/96 (66.67%)** | **+3.13 pp** | **`[-2.56, +8.82]`** | **4 / 7** | **4.81x（均值 4.89x）** | **2.85x** | **全部通过** |

## 4. 四项核心技术发现与证伪记录

### 4.1 数学等价的结构加速（零精度损失）

1. **`FastDinoWMUnroll`（`experiments/fast_predictor.py`，1.71x）**：
   - 将未对齐维度零填充至 16 字节对齐（Push-T `414 -> 416`，MetaWorld `424 -> 432`，保持 `LayerNorm` 仅作用于原有效维）。
   - 用无掩码分块 SDPA（`f0->f0` 与 `f1->[f0,f1]`）替代布尔 `attn_mask`，启用 FlashAttention 并省去 25% 无效注意力计算。
   - 复用 `h=0 -> h=1` 逐层可微 `(K0, V0)` 缓存，在最后一层跳过无用 `f0` 输出与 FFN，配合 `torch.compile(mode="default")` 与末帧输出模式。FP32 误差 `2.38e-7`，6 步梯度余弦 `1.000000`。
2. **`FastAdaLNUnroll`（`experiments/fast_adaln_predictor.py`，8.21x）**：
   - 针对 `VisionTransformerAdaLN`（`dim=400`, `16 heads`, `head_dim=25`, 3D RoPE），将奇数 `head_dim=25` 零填充至 `32` 并显式传入 `scale=25**-0.5=0.2` 启用 FlashAttention。
   - 预计算 FP32 3D RoPE 查表（严格匹配上游 `.repeat(1, 2)` 布局），以广播形状 `[B, T_w, 1, 400]` 计算 `adaLN_modulation`（消除 256 倍 `repeat_interleave` 显存开销），复用 `B=1` 初始 `predictor_embed`、`h>=2` 的 `tok_prev`、`h=0->1` 后置 RoPE KV 缓存与末层 `f0` 跳过。
   - 对 `z_all` 时间切片显式调用 `.contiguous()`，确保编译后张量步长与 `T` 无关（跨 `T ∈ {6, 5, 2}` 零重编译）。单轮 `B=300` 从 `2150.5 ms` 降至 `261.96 ms`（**8.21x**），显存从 `8.00 GB` 降至 `3.09 GB`，FP32 误差 `4.77e-7`，6 步梯度余弦 `1.000000`。

### 4.2 10-bit FP16 显著优于 7-bit BF16 的自回归反向传播（BPTT）

- 在 RTX 5090（`sm_120`）上，`torch.float16` 与 `torch.bfloat16` 的 Tensor Core 延迟持平，且 `autocast` 自动保持 `LayerNorm` 与 L2 目标在 FP32，全程零 NaN/Inf。
- 对照 FP32 真值：
  - **DINO-WM**：前向误差降低 **18 倍**（`0.00381 -> 0.000213`），6 步 BPTT 梯度相对 L2 误差降低 **14.5 倍**（`36.4% -> 2.5%`，余弦 `0.9598 -> 0.99969`）。
  - **JEPA-WM**：前向误差降低 **7.1 倍**（`0.002441 -> 0.000345`），6 步 BPTT 梯度相对 L2 误差降低 **5.1 倍**（`9.8% -> 1.9%`，余弦 `0.99983`）。

### 4.3 盆地锁定混合优化 + 平滑度过滤 + 无量纲重启 + 闭环热启动保护

- **阶段 1（精确 CEM）**：`N=300` 在 `C ∈ [5, 14]` 内运行，满足 `std_mean <= 0.55` 且 `rel_min_improve <= 0.12` 时交接。
- **阶段 2（多起点批量 Adam + 平滑度过滤）**：`K=8, S=10` 三档学习率 `[0.020, 0.045, 0.075]` 余弦衰减；随后以 `B=8, sigma=0.04`（~12 ms）检查邻域平均代价，过滤孤立模型幻觉尖峰。
- **无量纲平台逃逸重启**：若 `iter0_min_cost > 0` 且 `best_cost / iter0_min_cost > 0.45`，换种子执行一次 `C=5` CEM + `K=8, S=10` Adam 逃逸并保留更低平滑代价解（在 `DINO-WM val96` 上触发 29/96 局、改善 11 局，净增 `+3.13 pp`）。
- **闭环重规划保护（MetaWorld）**：在 `HybridCEMAdamPlanner` 中按已执行步数 `shift = num_act_stepped` 平移复用上一轮动作均值（`warm_std_scale=0.5`），支持 `warm_cem_iters_min/max` 缩短热重规划预算，并**严格限定仅冷启动重规划（`not used_warm_start`）允许触发平台重启**（防止低初始代价的热重规划误触发重启）。

### 4.4 已证伪路线（避免重复投入）

- **静态张量级 FP8（`experiments/fp8_linear.py`）**：在 `sm_120` 上单轮可提速 `1.40x`（`245 ms`），但在阶段 1 会引发早期精英替换与盆地跳变（`fp8_a_es_std030` 翻转数从 3 局增至 16 局，`CI_lo = -8.82 pp`），在重启分支中则使重启胜率归零（`0/3` vs FP16 `3/3`）。
- **中后期样本缩容（`N=96` 或 `itr>=6 N=160`）**：在 `DINO-WM val96` 上丢掉 4 个晚收敛局（`64/96 -> 60/96`）。
- **中间 horizon 筛查（`h=3/4`）**：第 5 轮后秩相关崩塌，掉分且增加翻转。
- **`max-autotune` / 手动静态 `CUDAGraph`**：`default` 编译已达硬件峰值 `99.5%`（`330.3 ms` vs `328.8 ms`），手动 `CUDAGraph` 还会额外锁定 `6 GB` 私有显存池。

## 5. 复现命令

```bash
# 1. Push-T × DINO-WM 冠军（val96，4 卡按 0/4 .. 3/4 并行）
CUDA_VISIBLE_DEVICES=0 "$JEPAWM_PYTHON" -u experiments/paired_eval.py \
  --mode paired --model dino-wm \
  --manifest "$JEPAWM_LOGS/manifests/pusht_val96_seed1_r8.json" \
  --out_dir "$JEPAWM_LOGS/stage5_val96_pusht_dinowm_bf16_fp16_v31_K8_S10_restart" \
  --shard 0/4 \
  --base_spec '{"preset":"baseline_30","dtype":"bf16","use_sdpa":true}' \
  --cand_spec fp16_v31_K8_S10_restart

# 2. Push-T × JEPA-WM（val96，16.35x 纯早停 fp16_fast_a_es_std030 或 22.24x 零调参混合 fp16_v31_K8_S10_restart）
CUDA_VISIBLE_DEVICES=0 "$JEPAWM_PYTHON" -u experiments/paired_eval.py \
  --mode paired --model jepa-wm \
  --manifest "$JEPAWM_LOGS/manifests/pusht_val96_seed1_r8.json" \
  --out_dir "$JEPAWM_LOGS/stage5_val96_pusht_jepawm_bf16_fp16_fast_a_es_std030" \
  --shard 0/4 \
  --base_spec '{"preset":"baseline_30","dtype":"bf16","use_sdpa":true,"eval_chunk_size":150}' \
  --cand_spec fp16_fast_a_es_std030

# 3. 汇总 Push-T 96 局与 21 轨迹聚类 95% CI
"$JEPAWM_PYTHON" experiments/paired_eval.py \
  --mode report --expected_n 96 \
  --out_dir "$JEPAWM_LOGS/stage5_val96_pusht_dinowm_bf16_fp16_v31_K8_S10_restart"

# 4. MetaWorld 48 局闭环正式评测（mw-reach-wall × JEPA-WM，17.69x 整局 / 19.48x 热重规划）
MUJOCO_GL=egl HF_HUB_OFFLINE=1 CUDA_VISIBLE_DEVICES=0 "$JEPAWM_PYTHON" -u experiments/paired_eval_mw.py \
  --mode paired --task reach-wall --model jepa-wm \
  --manifest "$JEPAWM_LOGS/manifests/mw_reach_wall_ep48.json" \
  --out_dir "$JEPAWM_LOGS/stage4_ep48_mw_reach_wall_jepawm_fp16_hybrid_warm_K8_S8" \
  --shard 0/4 --dtype bf16 --use_sdpa true \
  --base_spec '{"preset":"baseline_15","dtype":"bf16","use_sdpa":true,"eval_chunk_size":100}' \
  --cand_spec mw_fp16_hybrid_warm_K8_S8

# 5. MetaWorld 48 局闭环正式评测（mw-reach × DINO-WM，3.60x 整局 / 4.28x 热重规划，any_step 95.8%）
MUJOCO_GL=egl HF_HUB_OFFLINE=1 CUDA_VISIBLE_DEVICES=0 "$JEPAWM_PYTHON" -u experiments/paired_eval_mw.py \
  --mode paired --task reach --model dino-wm \
  --manifest "$JEPAWM_LOGS/manifests/mw_reach_ep48.json" \
  --out_dir "$JEPAWM_LOGS/stage4_ep48_mw_reach_dinowm_fp16_hybrid_warm_K8_S8" \
  --shard 0/4 --dtype bf16 --use_sdpa true \
  --base_spec '{"preset":"baseline_15","dtype":"bf16","use_sdpa":true}' \
  --cand_spec mw_fp16_hybrid_warm_K8_S8
```
