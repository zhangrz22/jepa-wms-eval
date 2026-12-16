#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/../.."
export JEPAWM_HOME="${JEPAWM_HOME:-$(dirname "$PWD")}"
export JEPAWM_DSET="$JEPAWM_HOME/datasets" JEPAWM_CKPT="$JEPAWM_HOME/checkpoints"
export DINOV2_LOCAL_REPO="$JEPAWM_HOME/third_party/dinov2"
export PYTHONPATH="$PWD:$PWD/jepa-wms${PYTHONPATH:+:$PYTHONPATH}"
export CUDA_VISIBLE_DEVICES="" SDL_AUDIODRIVER=dummy OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 OPENBLAS_NUM_THREADS=1
export JEPAWM_LOGS="${1:?Specify a new output directory}"
mkdir "$JEPAWM_LOGS"
export JEPAWM_LOGS="$(realpath "$JEPAWM_LOGS")"
python -c 'from research.adaptive_spectrum.test_elite import test_elite; test_elite()'
workers="${2:-1}"
[[ "$workers" =~ ^[1-9][0-9]*$ ]] && ((workers<=21)) || exit 2
pids=()
for ((i=0; i<workers; i++)); do
    python -u research/adaptive_spectrum/elite_probe.py "$i" "$workers" > "$JEPAWM_LOGS/elite-$i.log" 2>&1 &
    pids+=("$!")
done
for pid in "${pids[@]}"; do wait "$pid"; done
python research/adaptive_spectrum/elite_report.py "$JEPAWM_LOGS"
