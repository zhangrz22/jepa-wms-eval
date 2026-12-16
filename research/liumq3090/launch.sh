#!/usr/bin/env bash
set -eu
cd "$(dirname "$0")/../.."
root="${1:-/data3/zhangrongzhou/world-model/liumq3090/fp32-v1}"
mkdir -p "$root"
export NVIDIA_TF32_OVERRIDE=0
export CUDA_VISIBLE_DEVICES=6,7,8,9
export TORCHINDUCTOR_CACHE_DIR="$root/inductor" TRITON_CACHE_DIR="$root/triton" TORCHINDUCTOR_COMPILE_THREADS=1
exec "${JEPAWM_PYTHON:-$HOME/miniconda3/envs/jepa-wms/bin/python}" -u research/liumq3090/dispatch.py "$root" >> "$root/scheduler.log" 2>&1
