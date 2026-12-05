# JEPA-WMs 完整规划评测

用两个参数选择数据集和模型，在 Linux RTX 3090 上运行 Meta FAIR 发布的规划评测。默认使用发布配置中的候选数、搜索轮数、预测深度和任务变体。例如 Push-T × DINO-WM 使用 300 个候选、30 轮 CEM、10 个精英、预测深度 6，完整评测 96 局。可选图像解码头和逐轮绘图默认关闭。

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

`--check` 检查资源路径、部分模拟器导入以及空闲卡。`--smoke` 在一张卡上使用调试预算跑通每个选定变体的一局。最后一条命令运行完整评测。指定多卡可加 `--gpus 4`；程序在可见卡中选择利用率为零、显存占用不超过 256 MiB 且无计算进程的 3090。评测按 rank 分配任务并生成随机数，复现实验时请记录卡数和实际运行的 YAML。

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

Push-T × DINO-WM 的独立配对实验中，15 轮和 30 轮分别成功 58/96 和 62/96，规划延迟中位数为 74.78 和 149.62 秒。减半轮数获得约 2 倍加速，但未达到预设的 3 个百分点非劣效标准。主入口默认仍为完整的 30 轮。此实验固定了任务清单和随机流；常规入口的单卡运行可能抽到不同任务。[96 局逐局记录](docs/results/paired.csv) · [统计摘要](docs/results/summary.json)
