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
export PYTHONPATH="$PYTHONPATH:$PWD/jepa-wms/scripts"
export JEPAWM_LOGS="$(realpath -m "${1:?new output path}")"
mkdir "$JEPAWM_LOGS"
export OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=1 NVIDIA_TF32_OVERRIDE=0 TORCHINDUCTOR_COMPILE_THREADS=1
cache="${PAPER_CACHE:-$JEPAWM_LOGS/cache}"
export TORCHINDUCTOR_CACHE_DIR="$cache/inductor" TRITON_CACHE_DIR="$cache/triton"
py="${JEPAWM_PYTHON:-$HOME/miniconda3/envs/jepa-wms/bin/python}"
mapfile -t cards < <("$py" -c 'from pusht_gpu_utils import probe
for c in probe()["gpus"]:
    if c["idle"] and c["index"] in (6,7,8,9) and c["name"].endswith("RTX 3090"):
        print(c["uuid"])')
(( ${#cards[@]} > 0 )) || exit 1
for i in "${!cards[@]}"; do
    CUDA_VISIBLE_DEVICES="${cards[i]}" "$py" -u research/paper/trace.py "$i" "${#cards[@]}" >"$JEPAWM_LOGS/$i.log" 2>&1 &
done
wait
test "$(ls "$JEPAWM_LOGS"/*.json | wc -l)" = 21
