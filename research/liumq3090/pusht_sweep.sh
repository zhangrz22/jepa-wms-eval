#!/usr/bin/env bash
set -eu
cd "$(dirname "$0")/../.."
root=/data3/zhangrongzhou/world-model/liumq3090/pusht-jepa-v1
export SPAR_PUSHT_SWEEP=1 CUDA_VISIBLE_DEVICES=7,8,9 NVIDIA_TF32_OVERRIDE=0
export TORCHINDUCTOR_CACHE_DIR="$root/inductor" TRITON_CACHE_DIR="$root/triton" TORCHINDUCTOR_COMPILE_THREADS=1
mkdir -p "$root"
py="$HOME/miniconda3/envs/jepa-wms/bin/python"
"$py" -u research/liumq3090/dispatch.py "$root" >> "$root/scheduler.log" 2>&1
"$py" research/liumq3090/pusht_report.py > "$root/results.md"
