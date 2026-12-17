#!/usr/bin/env bash
set -eu
cd "$(dirname "$0")/../.."
root="${1:-/data3/zhangrongzhou/world-model/liumq3090/fp32-v1}"
if [[ "${LIUMQ_NO_GUIDE:-0}" == 1 ]]; then
    root="${1:-/data3/zhangrongzhou/world-model/liumq3090/fp32-no-guide-v1}"
    export CUDA_VISIBLE_DEVICES="${LIUMQ_GPUS:-0,1,2,3,4,5,6,7,8,9}"
else
    export CUDA_VISIBLE_DEVICES=6,7,8,9
fi
mkdir -p "$root"
export NVIDIA_TF32_OVERRIDE=0
export TORCHINDUCTOR_CACHE_DIR="$root/inductor" TRITON_CACHE_DIR="$root/triton" TORCHINDUCTOR_COMPILE_THREADS=1
exec "${JEPAWM_PYTHON:-$HOME/miniconda3/envs/jepa-wms/bin/python}" -u research/liumq3090/dispatch.py "$root" >> "$root/scheduler.log" 2>&1
