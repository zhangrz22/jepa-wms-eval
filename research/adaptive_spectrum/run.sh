#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/../.."
export JEPAWM_HOME="${JEPAWM_HOME:-$(dirname "$PWD")}"
export JEPAWM_DSET="$JEPAWM_HOME/datasets" JEPAWM_CKPT="$JEPAWM_HOME/checkpoints"
export DINOV2_LOCAL_REPO="$JEPAWM_HOME/third_party/dinov2"
export PYTHONPATH="$PWD:$PWD/jepa-wms${PYTHONPATH:+:$PYTHONPATH}"
export CUDA_VISIBLE_DEVICES="" SDL_AUDIODRIVER=dummy OMP_NUM_THREADS=6 OPENBLAS_NUM_THREADS=1
export JEPAWM_LOGS="${1:?Specify a new output directory}"
mkdir "$JEPAWM_LOGS"
export JEPAWM_LOGS="$(realpath "$JEPAWM_LOGS")"
python -c 'from research.adaptive_spectrum.test_spectrum import test_power; test_power()'
python -u research/adaptive_spectrum/probe.py > "$JEPAWM_LOGS/probe.log" 2>&1
for stage in nonzero replay; do
    python -u "research/adaptive_spectrum/$stage.py" "$JEPAWM_LOGS/probe.log" > "$JEPAWM_LOGS/$stage.log" 2>&1
done
python research/adaptive_spectrum/analyze.py "$JEPAWM_LOGS"
