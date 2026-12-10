#!/usr/bin/env bash
set -eu
cd "$(dirname "$0")/../.."
out=../logs/selective_extension
scripts=research/selective_extension
py="$HOME/miniconda3/envs/jepa-wms/bin/python"
while [ ! -s "$out/mechanism.txt" ]; do sleep 40; done
# post.sh writes the mechanism summary after releasing both cards.
label=$(cat "$out/frozen_choice.txt")
depth=$(echo "$label" | cut -d- -f2)
bash "$scripts/two_cards.sh" development "horizon-$depth-50"
bash "$scripts/two_cards.sh" confirmation "horizon-$depth-50"
for split in development confirmation; do
    "$py" "$scripts/report.py" "$out/$split" "$split" > "$out/${split}_with_horizon.json"
done
