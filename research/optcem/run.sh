#!/usr/bin/env bash
set -eu
cd "$(dirname "$0")/../.."
export PATH="$HOME/miniconda3/envs/jepa-wms/bin:$PATH"
export JEPAWM_HOME="$(dirname "$PWD")"
export JEPAWM_DSET="$JEPAWM_HOME/datasets" JEPAWM_CKPT="$JEPAWM_HOME/checkpoints"
export DINOV2_LOCAL_REPO="$JEPAWM_HOME/third_party/dinov2"
export JEPAWM_LOGS="/data3/zhangrongzhou/world-model/optcem/$1"
mkdir -p "$JEPAWM_LOGS"
export TORCHINDUCTOR_CACHE_DIR="$JEPAWM_LOGS/inductor" TRITON_CACHE_DIR="$JEPAWM_LOGS/triton"
export NVIDIA_TF32_OVERRIDE=0 TORCHINDUCTOR_COMPILE_THREADS=1 OMP_NUM_THREADS=4 SDL_AUDIODRIVER=dummy
export CUDA_VISIBLE_DEVICES=""
gpu=$(PYTHONPATH=jepa-wms/scripts python -c 'import sys
from pusht_gpu_utils import probe
gpu = next((g for g in probe()["gpus"] if g["index"]==int(sys.argv[1]) and 6<=g["index"]<=9 and g["idle"] and g["name"].endswith("RTX 3090")), None)
if not gpu: sys.exit("Requested 3090 unavailable")
print(gpu["uuid"])' "$2")
export CUDA_VISIBLE_DEVICES="$gpu"
test ! -e "$JEPAWM_LOGS/$3.jsonl"
exec python -u research/optcem/paired.py "$3" > "$JEPAWM_LOGS/$3.log" 2>&1
