#!/usr/bin/env bash
# Called inside a newly assigned scheduler slot, before the baseline process starts.
set -eu
ticket="$1"
gpu="$CUDA_VISIBLE_DEVICES"
[[ "$gpu" =~ ^[01346-9]$ ]] || exit 0
mkdir "$ticket/claimed" 2>/dev/null || exit 0
exec >> "$ticket/pilot.log" 2>&1
trap 'echo $? > "$ticket/exit_code"' EXIT
echo "$(date) GPU $gpu next $JEPAWM_LOGS"
export JEPAWM_LOGS="$ticket"
export OMP_NUM_THREADS=4 NVIDIA_TF32_OVERRIDE=0
python_bin="${JEPAWM_PYTHON:-$HOME/miniconda3/envs/jepa-wms/bin/python}"
uuid=$(PYTHONPATH="$PWD/jepa-wms/scripts:$PYTHONPATH" "$python_bin" -c 'import os
from pusht_gpu_utils import probe
card = next(c for c in probe()["gpus"] if str(c["index"]) == os.environ["CUDA_VISIBLE_DEVICES"])
assert card["idle"] and card["name"].endswith("RTX 3090"), card
print(card["uuid"])')
export CUDA_VISIBLE_DEVICES="$uuid"
"$python_bin" -u -m "research.adaptive_spectrum.${2:-gpu}"
echo "$(date) finished"
