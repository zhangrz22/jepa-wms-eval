#!/usr/bin/env bash
set -eu
cd "$(dirname "$0")/../.."
export JEPAWM_HOME="${JEPAWM_HOME:-$(dirname "$PWD")}"
export JEPAWM_DSET="${JEPAWM_DSET:-$JEPAWM_HOME/datasets}"
export JEPAWM_CKPT="${JEPAWM_CKPT:-$JEPAWM_HOME/checkpoints}"
export DINOV2_LOCAL_REPO="${DINOV2_LOCAL_REPO:-$JEPAWM_HOME/third_party/dinov2}"
export JEPAWM_LOGS="${JEPAWM_LOGS:-$JEPAWM_HOME/logs/optcem}"
export PYTHONPATH="$PWD:$PWD/jepa-wms${PYTHONPATH:+:$PYTHONPATH}"
export SDL_AUDIODRIVER=dummy
if [[ "${1:-}" == --check-all ]]; then
    export LD_LIBRARY_PATH="$HOME/.mujoco/mujoco210/bin:/usr/lib/nvidia${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
    exec "${JEPAWM_PYTHON:-$HOME/miniconda3/envs/jepa-wms/bin/python}" research/optcem/check.py
fi
ticket="/data3/zhangrongzhou/world-model/optcem/full96-v1"
if [[ "$JEPAWM_LOGS" == */fp32-v1/optcem* && -f "$ticket/pending" && ! -d "$ticket/claimed" ]]; then
    bash research/adaptive_spectrum/handoff.sh "$ticket" full96 || echo "See $ticket/pilot.log"
fi
exec bash jepa-wms/scripts/benchmark.sh "$@"
