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
IFS=, read -ra cards <<< "${CUDA_VISIBLE_DEVICES:?Select two idle GPU indices, comma-separated}"
[[ ${#cards[@]} == 2 && ${cards[0]} != "${cards[1]}" ]] || exit 2
for slot in 0 1; do
    gpu=${cards[$slot]}
    [[ "$gpu" =~ ^[0-9]+$ ]] || exit 2
    "${JEPAWM_PYTHON:-python}" -u research/selective_extension/experiment.py "$out" "$split" "$@" --gpu "$gpu" --slots 2 --slot "$slot" > "$out/two_$gpu.log" 2>&1 &
    pids+=("$!")
done
status=0
for pid in "${pids[@]}"; do wait "$pid" || status=1; done
exit "$status"
