#!/usr/bin/env bash
set -eu
cd "$(dirname "$0")/../.."
export JEPAWM_DSET="${JEPAWM_DSET:-$PWD/../datasets}" JEPAWM_CKPT="${JEPAWM_CKPT:-$PWD/../checkpoints}" DINOV2_LOCAL_REPO="${DINOV2_LOCAL_REPO:-$PWD/../third_party/dinov2}" OPENBLAS_NUM_THREADS=1
split=$1
shift
out="../logs/selective_extension/$split"
mkdir -p "$out"
pids=()
for gpu in {0..9}; do
    "$HOME/miniconda3/envs/jepa-wms/bin/python" -u research/selective_extension/experiment.py "$out" "$split" "$@" --gpu "$gpu" > "$out/gpu$gpu.log" 2>&1 &
    pids+=("$!")
done
status=0
for pid in "${pids[@]}"; do wait "$pid" || status=1; done
exit "$status"
