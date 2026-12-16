#!/usr/bin/env bash
set -eu
cd "$(dirname "$0")/../.."
root=/data3/zhangrongzhou/world-model/demoprop/restrict-v1
mkdir -p "$root"
export CUDA_VISIBLE_DEVICES=6,7,8,9
export JEPAWM_PYTHON="$HOME/miniconda3/envs/jepa-wms/bin/python"
export PATH="$(dirname "$JEPAWM_PYTHON"):$PATH"
export JEPAWM_HOME="$(dirname "$PWD")"
export JEPAWM_CKPT="$JEPAWM_HOME/checkpoints" JEPAWM_DSET="$JEPAWM_HOME/datasets"
export DINOV2_LOCAL_REPO="$JEPAWM_HOME/third_party/dinov2"
exec "$JEPAWM_PYTHON" -u research/demoprop/dispatch.py "$root"
