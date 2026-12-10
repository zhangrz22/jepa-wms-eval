#!/usr/bin/env bash
set -eu
cd "$(dirname "$0")/../.."
out=../logs/selective_extension
scripts=research/selective_extension
py="$HOME/miniconda3/envs/jepa-wms/bin/python"
while [ ! -s "$out/confirmation_summary.json" ]; do sleep 40; done
bash "$scripts/two_cards.sh" development audit
"$py" "$scripts/mechanism.py" "$out/development/audit" > "$out/mechanism.txt"
