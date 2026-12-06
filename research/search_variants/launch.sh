#!/usr/bin/env bash
set -eu
out=${1:?output directory}
shift
cards=("$@")
slots=${#cards[@]}
(( slots > 0 ))
mkdir -p "$out"
for stage in first matched; do
    args=()
    if [[ "$stage" == matched ]]; then args=(--matched); fi
    pids=()
    for slot in "${!cards[@]}"; do
        card=${cards[$slot]}
        (
            while nvidia-smi -i "$card" --query-compute-apps=pid --format=csv,noheader | grep -q '[0-9]'; do sleep 8; done
            python -u research/search_variants/run_variants.py "$out" --gpu "$card" --slot "$slot" --slots "$slots" "${args[@]}"
        ) > "$out/${stage}_resume_$card.log" 2>&1 &
        pids+=("$!")
    done
    failed=0
    for pid in "${pids[@]}"; do wait "$pid" || failed=1; done
    if (( failed )); then exit 1; fi
done
