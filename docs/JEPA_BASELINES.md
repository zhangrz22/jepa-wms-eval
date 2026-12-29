> 历史研究记录。文中的主方法、基线和命令沿用当时的定义。最终 SPAR 设置见[方法说明](../research/optcem/)，版本差异见[研究历程](RESEARCH_HISTORY.md)。

# JEPA 世界模型规划加速：外部基线筛选

2026-12-13 · Push-T、PointMaze、Wall、MetaWorld Reach、MetaWorld Reach-Wall × DINO-WM、JEPA-WM

## 选型结论

按四个条件筛选：顶会正式收录、作者公开实现、原研究直接面向 JEPA 世界模型规划、可快速接入现有冻结权重。在本次核验范围内，**尚未找到同时满足四项且可直接覆盖十组的外部方法**。优先核验 GRASP 的作者适配版，跟踪 COSTGRAD 的代码发布。未做 GPU 试跑，十组兼容性均待实测。

## JEPA 的时间线

- **2022 年**，Yann LeCun 在《A Path Towards Autonomous Machine Intelligence》中提出 JEPA 架构。**2023 年**，I-JEPA 作为图像自监督方法发表于 CVPR。[概念原文](https://openreview.net/forum?id=BZ5a1r-kVsf) · [CVPR 2023 论文](https://openaccess.thecvf.com/content/CVPR2023/html/Assran_Self-Supervised_Learning_From_Images_With_a_Joint-Embedding_Predictive_Architecture_CVPR_2023_paper.html)
- **2025 年 12 月**，本项目使用的 Meta JEPA-WMs 研究公开预印本，论文标注于 **2026 年 5 月**发表于 TMLR。它提供当前的权重、评测任务和原始 CEM 参照。[论文](https://arxiv.org/abs/2512.24497) · [上游仓库](https://github.com/facebookresearch/jepa-wms)

## 最接近的三项工作

| 方法 | 核验结果 | 对当前实验的建议 |
|---|---|---|
| **GRASP**，ICML 2026 | 联合优化动作与中间潜状态。原论文包含 DINO-WM 实验，作者另行公开 JEPA-WMs 专用实现。原论文与后续适配版的证据范围不同。 | 若接受作者官方适配，优先试 MetaWorld Reach。专用仓库有规划器和注册代码，但 README 示例 YAML 路径返回 404。需核对梯度开关、目标函数及推理显存。若坚持原论文直接验证 Meta JEPA-WMs，暂缓纳入。 |
| **COSTGRAD**，NeurIPS 2026 | 用目标代价梯度筛选空间 token。项目页列出冻结发布权重上的 Push-T、PointMaze、Wall 和 MetaWorld Reach。作者标注代码待发布。 | 研究对象最匹配，等待正式代码。论文报告 AdaLN 和拼接式预测器表现不同，不能将 JEPA-WM 的收益直接套到 DINO-WM。Reach-Wall 也需单独验证。 |
| **Sparse Imagination**，ICLR 2026 | 作者公开了基于 DINO-WM 的训练与规划代码，通过稀疏训练使模型适应不同 token 数量。 | 需要匹配的稀疏训练权重，无法直接作为当前冻结权重的免训练加速对照。 |

- GRASP：[会议记录](https://icml.cc/virtual/2026/poster/64851) · [论文](https://arxiv.org/abs/2602.00475) · [主仓库](https://github.com/michael-psenka/grasp) · [作者 JEPA-WMs 适配](https://github.com/michael-psenka/jepa-wms-grasp) · [规划器代码](https://github.com/michael-psenka/jepa-wms-grasp/blob/main/evals/simu_env_planning/planning/planning/planner.py)
- COSTGRAD：[会议记录](https://neurips.cc/virtual/2026/poster/153731) · [论文](https://arxiv.org/abs/2610.10274) · [作者页面与发布权重结果](https://ycxuyingchen.github.io/costgrad/)
- Sparse Imagination：[会议记录](https://iclr.cc/virtual/2026/poster/10008222) · [作者代码](https://github.com/joon-stack/sparse_imagination)

## 对原建议的修正

| 方法 | 处理与原因 |
|---|---|
| [MPPI 相关工作，ICRA 2017](https://doi.org/10.1109/ICRA.2017.7989202) | 早于 JEPA，原研究为通用模型预测控制。上游内置这一规划器仅说明工程上可调用。 |
| [Nevergrad](https://github.com/facebookresearch/nevergrad) | 通用无梯度优化工具库，NGOpt 需要单独指定。尚无本次要求的 JEPA 专项顶会论文依据。 |
| [iCEM，CoRL 2020](https://proceedings.mlr.press/v155/pinneri21a.html) | 早于 JEPA。保留本地已有实验作为搜索消融，论文集于 2021 年出版。 |
| [ToMe，ICLR 2023](https://github.com/facebookresearch/ToMe) | 原工作面向通用 ViT。迁移至世界模型需处理时序、空间位置和密集输出。 |
| [DemoProp](https://arxiv.org/abs/2611.25347) | 论文直接研究 JEPA-WM 与 DINO-WM 的搜索和评分，本次只核实到预印本，顶会收录与作者代码尚待确认。 |

## 当前可以做的比较

十组实验以各自发布配置的完整 CEM 为共同参照。把已实现的 16 轮 iCEM 和跨轮复用方案 reuse12 标为本地对照，按已有覆盖范围报告。新方法先做同一任务的单局检查，再在相同权重、起点、目标、规划种子和硬件上配对报告成功率、规划 p50/p95 与峰值显存。GRASP 涉及反向传播，比较时计入完整优化耗时。[本地规划器入口](../jepa-wms/evals/simu_env_planning/planning/gc_agent.py) · [已有实验](EXPERIMENTS.md)
