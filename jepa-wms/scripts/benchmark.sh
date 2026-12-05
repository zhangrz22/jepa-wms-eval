#!/usr/bin/env bash
set -eu
if [[ -d "$HOME/.mujoco/mujoco210/bin" ]]; then
  export LD_LIBRARY_PATH="$HOME/.mujoco/mujoco210/bin:/usr/lib/nvidia${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
fi
exec "${JEPAWM_PYTHON:-$HOME/miniconda3/envs/jepa-wms/bin/python}" "$(dirname "$0")/benchmark.py" "$@"
