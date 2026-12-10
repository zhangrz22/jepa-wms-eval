#!/usr/bin/env bash
set -eu
cd "$(dirname "$0")/../.."
export JEPAWM_DSET="$PWD/../datasets" JEPAWM_CKPT="$PWD/../checkpoints" DINOV2_LOCAL_REPO="$PWD/../third_party/dinov2" OPENBLAS_NUM_THREADS=1
split=$1
shift
if [[ "$split" == confirmation && " $* " != *" impact-"* ]]; then
    set -- "$@" impact-2-50
fi
out="../logs/selective_extension/$split"
mkdir -p "$out"
pids=()
for gpu in 8 9; do
    "$HOME/miniconda3/envs/jepa-wms/bin/python" -u research/selective_extension/experiment.py "$out" "$split" "$@" --gpu "$gpu" --slots 2 --slot "$((gpu-8))" > "$out/two_$gpu.log" 2>&1 &
    pids+=("$!")
done
status=0
for pid in "${pids[@]}"; do wait "$pid" || status=1; done
exit "$status"
