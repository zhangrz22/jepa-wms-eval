#!/usr/bin/env bash
set -eu
cd "$(dirname "$0")/../.."
export JEPAWM_HOME="${JEPAWM_HOME:-$(dirname "$PWD")}"
export JEPAWM_DSET="${JEPAWM_DSET:-$JEPAWM_HOME/datasets}"
export JEPAWM_CKPT="${JEPAWM_CKPT:-$JEPAWM_HOME/checkpoints}"
export DINOV2_LOCAL_REPO="${DINOV2_LOCAL_REPO:-$JEPAWM_HOME/third_party/dinov2}"
export JEPAWM_LOGS="${JEPAWM_LOGS:-$JEPAWM_HOME/logs/demoprop}"
export PYTHONPATH="$PWD/jepa-wms${PYTHONPATH:+:$PYTHONPATH}"
export SDL_AUDIODRIVER=dummy
exec bash jepa-wms/scripts/benchmark.sh "$@"
