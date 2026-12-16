#!/usr/bin/env bash
set -eu
cd "$(dirname "$0")/../.."
export JEPAWM_HOME="${JEPAWM_HOME:-$(dirname "$PWD")}"
export JEPAWM_DSET="${JEPAWM_DSET:-$JEPAWM_HOME/datasets}"
export JEPAWM_CKPT="${JEPAWM_CKPT:-$JEPAWM_HOME/checkpoints}"
export DINOV2_LOCAL_REPO="${DINOV2_LOCAL_REPO:-$JEPAWM_HOME/third_party/dinov2}"
export JEPAWM_LOGS="${JEPAWM_LOGS:-$JEPAWM_HOME/logs/liumq3090}"
export PYTHONPATH="$PWD:$PWD/jepa-wms${PYTHONPATH:+:$PYTHONPATH}"
export SDL_AUDIODRIVER=dummy
if [[ "${1:-}" == --check-all ]]; then
    export LD_LIBRARY_PATH="$HOME/.mujoco/mujoco210/bin:/usr/lib/nvidia${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
    exec "${JEPAWM_PYTHON:-$HOME/miniconda3/envs/jepa-wms/bin/python}" research/liumq3090/check.py
fi
exec bash jepa-wms/scripts/benchmark.sh "$@"
