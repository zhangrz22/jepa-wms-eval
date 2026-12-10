#!/usr/bin/env bash
set -eu
cd "$(dirname "$0")/../.."
out=../logs/selective_extension
scripts=research/selective_extension
py="$HOME/miniconda3/envs/jepa-wms/bin/python"
# The initial jobs already own cards 8 and 9. Wait for them to release their locks.
while pgrep -f '^/home/zhangrongzhou/miniconda3/envs/jepa-wms/bin/python -u research/selective_extension/experiment.py .* --gpu [89]$' >/dev/null; do sleep 30; done
bash "$scripts/two_cards.sh" development reuse12 impact-2-50 short-2-50 random-2-50 uniform-2-50 direction-2-50 impact-3-50
"$py" "$scripts/report.py" "$out/development" development > "$out/development_summary.json"
winner=$("$py" -c 'import json,sys; d=json.load(open(sys.argv[1])); print(max((k for k in d if k.startswith(("impact","direction"))),key=lambda k:(d[k]["wins"],-d[k]["p50"])))' "$out/development_summary.json")
depth=$(echo "$winner" | cut -d- -f2)
echo "$winner" > "$out/frozen_choice.txt"
bash "$scripts/two_cards.sh" confirmation reuse12 "$winner" "short-$depth-50" "uniform-$depth-50" "random-$depth-50"
"$py" "$scripts/report.py" "$out/confirmation" confirmation > "$out/confirmation_summary.json"
