# Simulator setup

Use Linux with a CUDA-capable NVIDIA GPU. The archived full evaluations used PyTorch 2.7.0. [requirements-eval.txt](../requirements-eval.txt) is a snapshot of a research environment. A fresh GPU installation has yet to be verified. For the tested CPU-only path see [the quick start](../README.md#start-without-a-gpu).

## Environment and assets

Run at repository root in an isolated environment. The original evaluator targets Python 3.10. Check the [upstream instructions](../jepa-wms/README.md) if CUDA or video packages differ on your platform.

```bash
conda create -n jepa-wms -c conda-forge python=3.10 ffmpeg=7
conda activate jepa-wms
python -m pip install -r requirements-eval.txt
python -m pip install --no-deps -e ./jepa-wms
export JEPAWM_PYTHON="$(command -v python)"
export JEPAWM_HOME="$PWD" JEPAWM_LOGS="$PWD/logs"
export JEPAWM_DSET="$PWD/datasets" JEPAWM_CKPT="$PWD/checkpoints"
export DINOV2_LOCAL_REPO="$PWD/third_party/dinov2"
mkdir -p "$JEPAWM_DSET" "$JEPAWM_CKPT" third_party
```

The path variables can point at existing assets. To prepare only Push-T with DINO-WM, obtain access to the [dataset](https://huggingface.co/datasets/facebook/jepa-wms) and [checkpoints](https://huggingface.co/facebook/jepa-wms). Authenticate locally if required.

```bash
hf auth whoami || hf auth login
python jepa-wms/src/scripts/download_data.py --dataset pusht --dataset-root "$JEPAWM_DSET"
wget -c -O "$JEPAWM_CKPT/dino_wm_pusht.pth.tar" https://dl.fbaipublicfiles.com/jepa-wms/pt_dino-wm.pth.tar
git clone https://github.com/facebookresearch/dinov2.git "$DINOV2_LOCAL_REPO"
python -c 'import os, torch; torch.hub.load(os.environ["DINOV2_LOCAL_REPO"], "dinov2_vits14", source="local")'
bash jepa-wms/scripts/benchmark.sh pusht dino-wm --planner spar --check
```

The first encoder load may download weights to the Torch Hub cache. The other paper tasks require more data. The following weight command downloads the full planning collection. Review the [asset list](../jepa-wms/scripts/benchmark_assets.py) first when storage is constrained. The simulator script installs the extra PointMaze and MetaWorld dependencies.

```bash
python jepa-wms/src/scripts/download_data.py --dataset pointmaze wall metaworld --dataset-root "$JEPAWM_DSET"
python jepa-wms/scripts/benchmark_assets.py --meta-weights
bash jepa-wms/scripts/setup_local_eval.sh simulators
```

## First run

Choose a free GPU using `CUDA_VISIBLE_DEVICES` if necessary. The launcher checks numeric physical indices or UUIDs, excludes compute processes and requires zero utilization with at most 256 MiB in use. `--check` only validates prerequisites and device availability. Run `--smoke` to test actual execution before collecting timings. The first call compiles the predictor. Compilation can take substantially longer than subsequent planning.

```bash
bash jepa-wms/scripts/benchmark.sh pusht dino-wm --planner spar --smoke
bash jepa-wms/scripts/benchmark.sh pusht dino-wm --planner optcem
bash jepa-wms/scripts/benchmark.sh pusht dino-wm --planner spar
```

See [benchmark profiles](../research/optcem/) for matched comparisons. The [Chinese guide](../README.zh-CN.md) also covers the upstream multi-view tasks. Historical RoboCasa XML dumps now refer to package-relative asset names. The RoboCasa installation supplies the actual simulator assets.
