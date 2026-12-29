# SPAR 与 JEPA-WMs 规划评测

[海报](paper/poster.pdf) · [主方法](spar/) · [论文结果](paper/) · [研究历程](docs/RESEARCH_HISTORY.md) · [对照方法](research/) · [配对实验](experiments/) · [实验日志](results/)

> 这份中文指南保留了早期 5090 配对评测和环境准备步骤。下文的 `--arms main` 指当时的自适应方案。论文版使用 `--planner spar`，详见[快速开始](README.md)、[研究历程](docs/RESEARCH_HISTORY.md)和[论文结果](paper/)。

## 项目目的与基线

本项目研究如何在**冻结世界模型权重**的条件下缩短一次规划的实际延迟，同时尽量保持任务成功率。使用者可以用「数据集 + 模型」运行完整评测；开发者可以在相同任务上比较完整规划和推理加速方法。

**每个组合的主基线**是用该组合的发布权重、规划配置和任务变体运行完整评测。以首个开发对象 **Push-T × DINO-WM** 为例，完整基线使用 300 个候选、10 个精英、30 轮 CEM 和预测深度 6，开环执行 30 个物理步，评测 96 局。本地启动器默认关闭可选解码头与逐轮绘图。其他组合的预算以各自 YAML 为准。[各组合配置](jepa-wms/configs/evals/simu_env_planning)

**加速方法如何判定有效？** 在 Push-T 上，使用相同的验证任务、规划种子和硬件重测完整基线与新方法。逐局计算加速倍数，要求中位数至少为 **1.5 倍**；计算成功率差（新方法减完整基线），要求按轨迹聚类的 95% 置信区间下界高于 **−3 个百分点**。历史 15 轮对照实现了 2 倍加速，但 96 局少成功 4 局，未达到第二项要求。[成功定义、计时范围与实验结果](docs/archive/EXPERIMENTS.md)

## 主方法与强基线

使用 [时序相关 CEM 与多起点 Adam](docs/METHOD.md)。在配对评测中，`--arms main` 自动选择当前主配置，DINO-WM × Push-T 用 `spectral300`，JEPA-WM × Push-T 用 `spectral150`，MetaWorld 的两个到达任务用 `guide_spectral`。后续优化与 `main` 同局重测，`base` 仍代表完整 CEM。

[结果与消融](docs/MERGED_RESULTS.md) · [历史草稿 PDF](docs/merged.pdf) · [历史草稿源文件](docs/merged.typ) · [实验日志与汇总表](results/2026-12-14/) · [复现步骤](docs/ACCEPTANCE.md)

新增可选的 [iCEM 对照与融合方法](research/icem/README.md)，[独立配对实验](results/2026-12-15/)沿用相同的任务和规划种子。下方发布配置保持不变。

**自适应预算。** [分项消融](results/2026-12-15/adaptive/)分别测试何时交给 Adam、何时结束精修、何时重启。随后比较[按搜索纪录分配计算](results/2026-12-15/progress/)和[按剩余步数提前结束精修](results/2026-12-15/remaining/)。在 Push-T 清单 A 上，`record_refine` 在 JEPA-WM 上将 96 局总耗时从 133.18 秒降到 124.31 秒，逐局成败不变，均成功 71 局。在 DINO-WM 上，同一规则虽节时 3.15%，却少成功 4 局。上述节时均相对同轮 `main`。[重算统计与离线看板](results/2026-12-15/adaptive/#复核已归档的结果)

在 RTX 5090 的 DINO-WM × Push-T 上，四个预选融合配置中，**`spectral300`** 在两份原验证清单上均通过完整 Base 的验收门槛。按三卡分片的配对消融结果，原 5090 清单成功数从 61/96 提至 75/96，P50 从 14.10 秒降至 1.69 秒，配对加速 8.52 倍。原 main 清单从 58/96 提至 74/96，P50 从 14.09 秒降至 1.87 秒，配对加速 7.51 倍。两组峰值显存均从 3.80 GB 增至 5.05 GB。两份清单共用 21 条来源轨迹。在单列的 185 个训练分区起始状态上，只有 `spectral150` 通过，成功数从 122 提高到 132，配对加速 12.68 倍。换一批任务前需重新验证。

在同一型号显卡的 JEPA-WM × Push-T 上，选 **`spectral150`**。原 5090 清单成功数从 61/96 提至 71/96，P50 从 52.10 秒降至 1.11 秒。逐局配对加速中位数为 47.08 倍，累计耗时比为 37.20 倍。完整 Base 每轮仍评 300 条，分两批各评 150 条。`spectral300` 多成功 1 局，配对加速 29.90 倍。

方法在 30 个物理步上生成有色噪声。[宽版](experiments/configs/spectral300.json)每轮搜索 300 条候选并保留 10 条精英，[窄版](experiments/configs/spectral150.json)每轮搜索 150 条并保留 5 条。FP16 快速预测器负责评分，达到条件后提前切换到八起点 Adam，精修后仍未达标时再重启一次。详见[规划器实现](spar/planner.py)与[四组验收、消融及重算命令](docs/ACCEPTANCE.md)。

在仓库根目录准备好环境后，用以下命令做一次空卡配对复测。输出目录须为新目录。只运行候选可将末尾的 `--arms base spectral300` 改为 `--arms spectral300`。分片数不同会改变执行顺序。完整实验沿用验收文档中的方法列表。

```bash
R="$JEPAWM_LOGS/spectral300_$(date +%Y%m%d_%H%M%S)"
mkdir -p "$R/manifests"
CUDA_VISIBLE_DEVICES="" "$JEPAWM_PYTHON" experiments/manifests.py --out_dir "$R/manifests"
"$JEPAWM_PYTHON" experiments/ablation_study.py "$R" --workers 1 \
  --model dino-wm --splits val96_seed1_r8 --arms base spectral300

J="$JEPAWM_LOGS/spectral150_$(date +%Y%m%d_%H%M%S)"
mkdir -p "$J"
cp -r "$R/manifests" "$J/"
"$JEPAWM_PYTHON" experiments/ablation_study.py "$J" --workers 1 \
  --model jepa-wm --splits val96_seed1_r8 --arms base spectral150
```

[合并记录和复测命令](docs/archive/BRANCH_MERGE.md)说明如何用同一入口测试两个分支和融合方案。原发布配置与下方完整评测命令继续保留。历史结果分别见[有色采样与精度复评](docs/archive/EXPERIMENTS.md)和[混合规划与按需补采样](docs/archive/PLANNING_UPDATE.md)。

## MetaWorld 到达任务的追加方案

原四种配置均未通过这两组验收。追加的 [`guide_spectral`](experiments/configs/guide_spectral.json) 在 150 条版上禁用重启，用手部坐标差修正近目标平移，保留每局七次世界模型规划。DINO-WM × Reach 从 19/48 提高到 37/48，配对加速 6.20 倍。JEPA-WM × Reach-Wall 从 14/48 提高到 32/48，加速 26.14 倍。这项方案依赖到达任务的坐标约定，在观察同批任务后设计。仅在这两项任务上使用[闭环执行入口](experiments/paired_eval_mw.py)才能应用反馈。参见[同轮四组对照命令](docs/ACCEPTANCE.md#metaworld-近目标方向反馈)。

## 开发入口

| 修改方向 | 实现入口 | 怎样验证 |
|---|---|---|
| 自适应停止或候选筛选 | [CEMPlanner.plan 与 Planner.cost_function](jepa-wms/evals/simu_env_planning/planning/planning/planner.py) | 记录每轮精英代价、实际候选数及停止轮次；与完整 30 轮和固定 15 轮分别做逐局比较。 |
| 复用 rollout 前缀 | [世界模型的 unroll](jepa-wms/app/vjepa_wm/modelcustom/simu_env_planning/vit_enc_preds.py) | 同一观测和动作前缀下比较复用前后的预测与代价；记录缓存命中率、峰值显存和实际延迟。 |
| 减少预测器处理的视觉 token | [DINO-WM 的 ViTPredictor](jepa-wms/app/plan_common/models/vit.py) | 先验证保留全部 token 能复现原始输出，再在同一候选池比较减少 token 后的精英重合率与规划延迟。 |

统一在 [GC_Agent.act](jepa-wms/evals/simu_env_planning/planning/gc_agent.py) 边界计时，预热后在调用前后同步 CUDA，报告 p50 和 p95。先在开发任务上选定方法和阈值，再冻结设置做配对验证。[配对入口](experiments/compare_plans.py)保存任务标识、随机种子、图像哈希、耗时和成败。[统计脚本](experiments/audit_plans.py)按来源轨迹计算区间，列出新增和丢失的成功局。

## 已有环境、数据和模型

以下命令都从本仓库根目录运行。可将数据和模型保存在任意磁盘。默认目录为仓库根目录下的 `datasets/`、`checkpoints/`、`third_party/dinov2/` 和 `logs/`。使用已有资源时，在当前 shell 指定实际目录。

```bash
conda activate jepa-wms
export JEPAWM_DSET=/path/to/datasets
export JEPAWM_CKPT=/path/to/checkpoints
export DINOV2_LOCAL_REPO=/path/to/dinov2
export JEPAWM_HOME="$PWD"
export JEPAWM_LOGS="$PWD/logs"
export JEPAWM_PYTHON="$(command -v python)"

bash jepa-wms/scripts/benchmark.sh pusht dino-wm --check
bash jepa-wms/scripts/benchmark.sh pusht dino-wm --smoke
bash jepa-wms/scripts/benchmark.sh pusht dino-wm
```

`--check` 检查资源路径、部分模拟器导入以及空闲卡。`--smoke` 在一张卡上使用调试预算跑通每个选定变体的一局。最后一条命令运行完整评测。指定多卡可加 `--gpus 4`；程序在可见卡中选择利用率为零、显存占用不超过 256 MiB 且无计算进程的 NVIDIA 显卡。评测按 rank 分配任务并生成随机数，复现实验时请记录卡数和实际运行的 YAML。

## 第一次安装与下载

以 Push-T × DINO-WM 为例，准备 Python 3.10、FFmpeg 7、可运行 CUDA 的 NVIDIA 驱动，以及下列三项资源：Push-T 轨迹、Push-T 专用规划权重、DINOv2 ViT-S/14 编码器代码和权重。

```bash
conda create -y -n jepa-wms -c conda-forge python=3.10 ffmpeg=7
conda activate jepa-wms
python -m pip install -r requirements-eval.txt
python -m pip install --no-deps -e ./jepa-wms
export JEPAWM_HOME="$PWD" JEPAWM_DSET="$PWD/datasets" JEPAWM_CKPT="$PWD/checkpoints"
export JEPAWM_LOGS="$PWD/logs" JEPAWM_PYTHON="$(command -v python)"
mkdir -p "$JEPAWM_DSET" "$JEPAWM_CKPT" third_party

# 在数据集页面获得访问权限后，登录同一账号的 read token。已有登录可直接复用。
hf auth whoami || hf auth login
python jepa-wms/src/scripts/download_data.py --dataset pusht --dataset-root "$JEPAWM_DSET"
wget -c -O "$JEPAWM_CKPT/dino_wm_pusht.pth.tar" https://dl.fbaipublicfiles.com/jepa-wms/pt_dino-wm.pth.tar

git clone https://github.com/facebookresearch/dinov2.git third_party/dinov2
export DINOV2_LOCAL_REPO="$PWD/third_party/dinov2"
python -c 'import torch; print(torch.cuda.is_available()); print(torch.hub.get_dir())'
python -c 'import os, torch; torch.hub.load(os.environ["DINOV2_LOCAL_REPO"], "dinov2_vits14", source="local")'
bash jepa-wms/scripts/benchmark.sh pusht dino-wm --smoke
```

离线机器可以直接复制解压后的训练和验证轨迹、规划权重、DINOv2 源码，以及 Torch Hub 的 `checkpoints/dinov2_vits14_pretrain.pth`。最后一项放在 `torch.hub.get_dir()` 打印目录下的 `checkpoints/`。下载中断后若只留下部分数据，先核对目录，再对指定数据集使用下载脚本的 `--force`。数据访问权限和模型直链见 [数据集](https://huggingface.co/datasets/facebook/jepa-wms) · [模型权重](https://huggingface.co/facebook/jepa-wms) · [上游下载表](jepa-wms/README.md)。

## 评测组合与资源

| 数据集参数 | 数据目录（相对于 JEPAWM_DSET） | 模型参数 | 额外依赖 |
|---|---|---|---|
| `pusht` | `pusht_noise/{train,val}/` | dino-wm、jepa-wm | DINOv2 ViT-S/14 |
| `pointmaze` | `point_maze/`，直接包含 actions.pth | dino-wm、jepa-wm | DINOv2、MuJoCo 2.1、mujoco-py、D4RL |
| `wall` | `wall_single/` | dino-wm、jepa-wm | DINOv2 |
| `metaworld` | `Metaworld/data/` | dino-wm、jepa-wm | DINOv2、MetaWorld 与对应 MuJoCo 运行时 |
| `robocasa` | `robocasa/combine_all_im256.hdf5` | dino-wm、jepa-wm、vj2ac | RoboCasa、robosuite、厨房资源及对应编码器 |
| `franka` | `franka_custom/data/` | dino-wm、jepa-wm、vj2ac、vj2ac_oss | 固定轨迹离线评测及对应编码器 |

前四个环境分别使用 `dino_wm_<数据集>.pth.tar` 或 `jepa_wm_<数据集>.pth.tar`。后两个环境共享 DROID 系列规划权重，依次为 `dino_wm_droid.pth.tar`、`jepa_wm_droid.pth.tar`、`vjepa2_ac_droid.pth.tar`，Franka 另支持 `vjepa2_ac_oss.pth.tar`。Franka 使用发布的评测片段，无需下载 DROID 原始训练集。

```bash
# 按需下载数据；如需全部 12 个规划权重，可使用 Meta 直链批量下载
python jepa-wms/src/scripts/download_data.py --dataset pointmaze wall metaworld --dataset-root "$JEPAWM_DSET"
python jepa-wms/scripts/benchmark_assets.py --meta-weights

# PointMaze / MetaWorld 的额外依赖
bash jepa-wms/scripts/setup_local_eval.sh simulators
bash jepa-wms/scripts/benchmark.sh pointmaze jepa-wm --gpus 2
bash jepa-wms/scripts/benchmark.sh metaworld dino-wm --variant reach-wall
```

RoboCasa/Franka 的 DINO-WM 仍使用 DINOv2。JEPA-WM 需将 DINOv3 源码放在 `$JEPAWM_HOME/dinov3`，将经授权下载的 `dinov3_vitl16_pretrain_lvd1689m-7c1da9a5.pth` 放在 `$JEPAWM_CKPT/dinov3/`。两个 V-JEPA 变体需将 [ViT-G 权重](https://dl.fbaipublicfiles.com/vjepa2/vitg.pt) 保存为 `$JEPAWM_CKPT/vjepa2_opensource/vjepa2_vit_giant.pth`。若编码器权重单独存放，设置 `JEPAWM_OSSCKPT` 指向上述子目录的父目录。RoboCasa 另运行 `bash jepa-wms/scripts/setup_local_eval.sh robocasa` 准备模拟器与厨房资源。

## 结果与代码来源

每次运行的实际配置在 `$JEPAWM_LOGS/<数据集>/<模型>/<时间戳>/<变体>.yaml`。对应的 `simu_env_planning/<变体>/eval.csv` 记录聚合结果，`episode_success` 为成功率。各任务的评价定义见对应环境实现，Franka 为离线评测。 [环境实现](jepa-wms/evals/simu_env_planning/envs) · [发布配置](jepa-wms/configs/evals/simu_env_planning)

源码基于 Meta FAIR 的提交 `13cf1d9c7e476f53c17714d2e0f1dc239a883ce0`。本地入口负责资源路径、空闲 GPU 检查和任务分发，并沿用数据读取、编码器加载和可选绘图的本地兼容处理。CEM 规划器、ViT 预测器和发布的评测 YAML 来自该提交。上游许可为 CC BY-NC 4.0，第三方组件见随附声明。[上游项目](https://github.com/facebookresearch/jepa-wms) · [许可证](LICENSE) · [第三方声明](jepa-wms/THIRD-PARTY-LICENSES.md)

完整基线、96 局配对验证、跨模型与跨环境复测见[实验记录与结论](docs/archive/EXPERIMENTS.md)。研究代码提供[固定任务清单、规划器对照与复现命令](research/cem_interventions/README.md)。

研究代码提供独立的 Push-T 固定任务入口，可比较完整规划、随机精算和低频动作筛选，并记录相同任务的动作与物理终态。[研究运行说明](research/pusht_recovery/README.md)
