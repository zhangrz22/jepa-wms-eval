#!/usr/bin/env bash
set -eu
cd "$(dirname "$0")/../.."
root="${1:-/data3/zhangrongzhou/world-model/icem/v1}"
mkdir -p "$root"
export CUDA_VISIBLE_DEVICES=6,7,8,9
exec "${JEPAWM_PYTHON:-$HOME/miniconda3/envs/jepa-wms/bin/python}" -u research/icem/dispatch.py "$root" >> "$root/scheduler.log" 2>&1
