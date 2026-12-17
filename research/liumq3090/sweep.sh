#!/usr/bin/env bash
set -eu
cd "$(dirname "$0")/../.."
root=/data3/zhangrongzhou/world-model/liumq3090/mw-sweep-v1
export LIUMQ_NO_GUIDE=1 MW_PROFILE=screen
bash research/liumq3090/launch.sh "$root/dev"
winner=$("$HOME/miniconda3/envs/jepa-wms/bin/python" research/liumq3090/select_profile.py "$root")
if [[ -n "$winner" ]]; then
    export MW_PROFILE="$winner"
    bash research/liumq3090/launch.sh "$root/full"
    "$HOME/miniconda3/envs/jepa-wms/bin/python" research/liumq3090/select_profile.py "$root" --report
fi
