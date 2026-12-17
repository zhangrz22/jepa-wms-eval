#!/usr/bin/env bash
set -eu
cd "$(dirname "$0")/../.."
profile="${ICEM_PROFILE:-original}"
case "$profile" in
    original) version=v1 ;;
    fast) version=fast-v1 ;;
    initial150) version=initial150-v1 ;;
    balanced) version=balanced-v1 ;;
    *) echo "Unknown ICEM_PROFILE" >&2; exit 2 ;;
esac
root="${1:-/data3/zhangrongzhou/world-model/icem/$version}"
mkdir -p "$root"
export CUDA_VISIBLE_DEVICES=6,7,8,9
exec "${JEPAWM_PYTHON:-$HOME/miniconda3/envs/jepa-wms/bin/python}" -u research/icem/dispatch.py "$root" --profile "$profile" "${@:2}" >> "$root/scheduler.log" 2>&1
