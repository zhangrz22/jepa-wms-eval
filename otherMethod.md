# MPPI NeverGrad iCEM ToMe四种可对比的方法

这四个方法**全部都是公开发表且开源的成熟工作**，但在你们 `5 个任务 × 2 个模型 = 10 组实验` 上的“直接可跑程度”不同：`MPPI` 和 `NeverGrad` 在 `jepa-wms` 仓库里已经开箱即用；`iCEM` 需要改几十行采样器代码；而 `ToMe` **不能直接照搬原版分类代码**，必须做适配密集预测（unmerge）的改造才能跑通 `DINO-WM` 和 `JEPA-WM`。

### 一、四方法发表情况与 10 组实验可直接运行性总览

| 方法 | 发表会议 / 期刊 | 官方开源情况 | 能否在 10 组实验上直接跑 | 改造工作量与核心注意点 |
| --- | --- | --- | --- | --- |
| **MPPI** | **ICRA 2017**（机器人顶会） | 广泛开源；**`jepa-wms` 已内置** `MPPIPlanner` | **可以直接跑（10/10）** | 改 YAML 即可跑；需调温度参数与噪声尺度，否则在 Push-T 等接触任务易掉点 |
| **NeverGrad** | **ACM SIGEVOlution 2021** / GECCO 竞赛平台；且被上游 **JEPA-WMs** 官方收录对比 | Meta FAIR 官方开源 [facebookresearch/nevergrad](https://github.com/facebookresearch/nevergrad)；**`jepa-wms` 已内置** `NevergradPlanner` | **可以直接跑（10/10）** | `pip install nevergrad` + 改配置即可；属黑盒优化器，本身不减少单次 rollout 耗时 |
| **iCEM** | **CoRL 2020**（机器人学习顶会） | 官方开源（见 [iCEM 项目主页](https://martius-lab.github.io/iCEM/) 的 `martius-lab/iCEM`） | **轻度适配后可跑（10/10）** | 在现有 `CEMPlanner` 中加 ~30–50 行代码（有色噪声 + 精英跨轮保留 + 样本衰减）即可 |
| **ToMe** | **ICLR 2023 Oral**（机器学习顶会口头报告） | Meta AI 官方开源 [facebookresearch/ToMe](https://github.com/facebookresearch/tome) | **需中度改造后可跑（10/10）** | **不可直接用原版分类 ToMe**：预测器是密集 patch 输出且要和 `z_goal` 算 L2，必须改为 **ToMeSD 式的 `merge → 计算 → unmerge**` |

---

### 二、逐方法详细分析

#### 1. MPPI（Model Predictive Path Integral Control）

* **发表与开源**：由 Williams 等人发表于机器人顶会 **ICRA 2017**（*Information Theoretic MPC for Model-Based Reinforcement Learning*），是模型预测控制与 MBRL 领域最经典的采样规划基线之一。
* **在你们 10 组实验上的可行性**：**10 组全部零代码改造直接跑**。你们克隆的 `jepa-wms` 仓库在 `planner.py` 中已经内置了 `MPPIPlanner`，与世界模型底座（`DINO-WM` / `JEPA-WM`）和任务环境（Push-T、PointMaze、Wall、MetaWorld）完全解耦，只需要在评测配置里把规划器切到 MPPI 并对齐总 rollout 预算（例如同为 `300 样本 × 30 轮` 或 `15 轮`）。
* **实验注意点**：MPPI 用指数加权软平均替代 CEM 的硬 Top-K 截断，对温度超参和噪声标准差较敏感；如果不调温度，在 `Push-T` 和 `MetaWorld` 这类非凸接触任务上可能不如 CEM 稳定，但在 `PointMaze` 和 `Wall` 导航任务上通常表现很强。

#### 2. NeverGrad（NG / NGOpt）

* **发表与开源**：由 Meta FAIR 团队开发并开源的无梯度黑盒优化平台 [facebookresearch/nevergrad](https://github.com/facebookresearch/nevergrad)（MIT 协议），相关平台论文发表于 **ACM SIGEVOlution 2021** 并长期作为 ACM GECCO 黑盒优化基准平台。
* **在你们 10 组实验上的可行性**：**10 组全部可直接跑**。`jepa-wms` 仓库已经内置了 `NevergradPlanner`，只需确保环境安装了 `nevergrad` 依赖即可一键切换。
* **实验注意点**：`NGOpt` 是元选择器，在连续动作空间和你们的预算下通常会自动选择对角 CMA-ES。它是**规划算法维度**的强对照（验证“同等前向预算下谁的成功率更高”），本身不会缩短单次预测器前向时间；如果你们的目标是提速，需要对比它与你们方法在**更低预算**下的成功率。

#### 3. iCEM（Improved Cross-Entropy Method）

* **发表与开源**：由 Pinneri 等人发表于机器人学习顶会 **CoRL 2020**（[Sample-efficient Cross-Entropy Method for Real-time Planning](https://proceedings.mlr.press/v155/pinneri21a/pinneri21a.pdf)），官方代码开源在 `martius-lab/iCEM`（链接见 [iCEM 项目主页](https://martius-lab.github.io/iCEM/)）。原论文在高维控制任务上证明其所需样本数可减少 **2.7–22×**。
* **在你们 10 组实验上的可行性**：**极易落地，10 组全适用**。官方仓库针对的是独立仿真环境，但算法本身非常干净，不需要直接照搬其整套框架——在你们现有 `CEMPlanner` 中补上三项核心改动（约 30–50 行代码）即可等价复现：
1. 用**时间相关的有色噪声**（如 `colorednoise` 生成功率谱指数 $\beta$ 的噪声）替代逐帧独立高斯噪声；
2. 每轮迭代保留一部分上一轮的**精英动作序列**（elite carryover），闭环 MPC 时顺移复用上一步精英；
3. 随迭代轮次按衰减系数递减每轮采样数（population decay）。


* **为什么最值得优先跑**：前面调研的 DemoProp 论文已经在完全同源的 Push-T 96 局上验证了 `iCEM` 在 `DINO-WM` 和 `JEPA-WM` 上都能在 1× 预算下带来近 10 个百分点的纯算法增益；把它放到你们的 10 组实验里测 **0.5× 预算（提速 ~2×）**，是最有说服力的免训规划器强基线。

#### 4. ToMe（Token Merging）

* **发表与开源**：由 Bolya 等人（Meta AI / Georgia Tech）发表于 **ICLR 2023 Oral**（*Token Merging: Your ViT But Faster*），官方开源仓库为 [facebookresearch/ToMe](https://github.com/facebookresearch/tome)。
* **在你们 10 组实验上的可行性**：**可以跑在全部 10 组上，但绝不能直接调用原版分类 ToMe 的 `patch.timm**`，原因有两个硬工程坑：
1. **密集预测的 Token 对齐问题**：原版 ToMe 面向图像分类，每一层永久减少 $r$ 个 token（最后只留 `[CLS]` 或全局平均）。但 `DINO-WM` 和 `JEPA-WM` 的 `ViTPredictor` 需要输出与输入分辨率一致的完整 patch token 网格，既要喂给下一步自回归预测，又要和编码后的目标特征 `z_goal` 逐 patch 计算 $L_2$ 代价。如果永久丢掉 token，维度和空间位置会直接对不上。
2. **正确改造方案（ToMeSD 范式）**：需要参考同一作者后续为密集预测提出的 [Token Merging for Fast Stable Diffusion (ToMeSD)](https://arxiv.org/html/2303.17604v1) 思路，在 `ViTPredictor` 的每个 Transformer Block 内部做 **`merge → Attention / MLP → unmerge`**：进入注意力/MLP 前合并相似 patch token，算完后把合并后的特征复制还原回原始 token 位置再接残差连接。这样外部输入输出维度完全不变，**对 `DINO-WM` 和 `JEPA-WM` 两个模型、全部 5 个任务都通用**。
3. **实际墙钟加速提醒**：正如 ICML 2025 的 [ToMA](https://icml.cc/virtual/2025/poster/46449) 所指出的，ToMeSD 中的 `index_select` / `index_add_` 离散访存在配合 FlashAttention / SDPA 时会引入额外调度开销，可能会吃掉一部分理论 FLOPs 收益。因此你们实测时一定要同时记录 **RTX 3090 真实墙钟耗时**，而不能只看理论计算量。



---

### 三、结合 10 组实验的实操建议

结合跑出来的基线数据（`PointMaze` 已达 80%–86%，`Push-T` 和 `Wall` 在 63%–75%，而 `MetaWorld Reach / Reach-Wall` 偏低，尤其是 `JEPA-WM` 在 `Reach-Wall` 上仅 `12.50%`），建议按投入产出比排序推进这四个基线：

1. **第一批（半天内跑出全 10 组数据）**：直接调用仓库内置的 **`MPPI`** 与 **`NeverGrad`**，补全同预算与低预算（如 0.5× 迭代）对照组。
2. **第二批（1 天内完成）**：在 `CEMPlanner` 里实现 **`iCEM`**，这是你们论文主表里最硬的“免训规划算法”对手。
3. **第三批（1–2 天完成）**：如果你们自己的创新点包含**视觉 Token 剪枝 / 稀疏预测**，再在 `ViTPredictor` 里实现 **ToMe（带 unmerge 的 ToMeSD 变体）**，作为“免训通用 ViT 加速”的直接对照组；如果你们的创新点纯在规划搜索侧，则把 ToMe 作为正交系统基线或消融项即可。