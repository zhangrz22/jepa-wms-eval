#!/usr/bin/env bash
# Run on the GPU host with network access. Re-run individual stages after an interruption.
set -euo pipefail
repo=$(cd "$(dirname "$0")/.." && pwd)
workspace=$(dirname "$repo")
envdir=$(dirname "$(dirname "${JEPAWM_PYTHON:-$HOME/miniconda3/envs/jepa-wms/bin/python}")")
conda_bin="${CONDA_EXE:-$HOME/miniconda3/bin/conda}"
if [[ "${CONDA_PREFIX:-}" != "$envdir" ]]; then
  exec "$conda_bin" run --no-capture-output -p "$envdir" bash "$0" "$@"
fi
store=${JEPAWM_HOME:-$workspace}
ckpt=${JEPAWM_OSSCKPT:-$workspace/checkpoints}
mkdir -p "$workspace/third_party"
clone() {
  if [[ ! -d "$2/.git" ]]; then git clone --depth 1 "$1" "$2"; fi
}
fetch() {
  [[ -s "$2" ]] && return
  mkdir -p "$(dirname "$2")"
  wget -c --tries=3 --timeout=40 -O "$2.part" "$1"
  mv -- "$2.part" "$2"
}
case "${1:-all}" in
  all)
    for stage in simulators robocasa encoders; do bash "$0" "$stage"; done ;;
  simulators)
    if [[ ! -f "$envdir/include/GL/osmesa.h" || ! -f "$envdir/include/GL/glew.h" || ! -x "$envdir/bin/patchelf" ]]; then
      "$conda_bin" install -y --freeze-installed -p "$envdir" -c conda-forge glew patchelf 'mesalib<25'
    fi
    export CPATH="$envdir/include${CPATH:+:$CPATH}"
    export LIBRARY_PATH="$envdir/lib${LIBRARY_PATH:+:$LIBRARY_PATH}"
    mkdir -p "$HOME/.mujoco"
    if [[ ! -f "$HOME/.mujoco/mujoco210/bin/libmujoco210.so" ]]; then
      archive="$HOME/.mujoco/mujoco210-linux-x86_64.tar.gz"
      fetch https://mujoco.org/download/mujoco210-linux-x86_64.tar.gz "$archive"
      tar -xzf "$archive" -C "$HOME/.mujoco"
      rm -- "$archive"
    fi
    export LD_LIBRARY_PATH="$HOME/.mujoco/mujoco210/bin:/usr/lib/nvidia${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
    python -m pip install 'cython<3' 'mujoco-py>=2.1,<2.2'
    clone https://github.com/Farama-Foundation/D4RL.git "$workspace/third_party/d4rl"
    clone https://github.com/Farama-Foundation/Metaworld.git "$workspace/third_party/metaworld"
    mw="$workspace/third_party/metaworld"
    mw_revision=0e699767bfc3bcbb88c76db4b315c32dfa1aaf78
    if ! git -C "$mw" cat-file -e "$mw_revision^{commit}" 2>/dev/null; then
      git -C "$mw" fetch --depth 1 origin "$mw_revision"
    fi
    git -C "$mw" switch --detach "$mw_revision"
    python -m pip install -e "$workspace/third_party/d4rl" -e "$workspace/third_party/metaworld"
    python -m pip install --no-deps --upgrade --target "$envdir/opt/metaworld-runtime" mujoco==3.3.7
    cd "$repo"
    python -c 'from evals.simu_env_planning.envs import pointmaze_gym_wrap, metaworld' ;;
  robocasa)
    clone https://github.com/Basile-Terv/robosuite.git "$workspace/third_party/robosuite"
    clone https://github.com/Basile-Terv/robocasa.git "$workspace/third_party/robocasa"
    rc="$workspace/third_party/robocasa"
    if [[ ! -e "$workspace/robocasa" ]]; then ln -s "$rc" "$workspace/robocasa"; fi
    python -m pip install -e "$workspace/third_party/robosuite" -e "$rc"
    assets="$rc/robocasa/models/assets"
    mkdir -p "$store/simulator-assets/robocasa"
    if [[ ! -L "$assets" ]]; then
      cp -a "$assets/." "$store/simulator-assets/robocasa/"
      mv "$assets" "$rc/robocasa/models/assets.source"
      ln -s "$store/simulator-assets/robocasa" "$assets"
    fi
    cd "$rc"
    python robocasa/scripts/download_kitchen_assets.py
    python robocasa/scripts/setup_macros.py ;;
  encoders)
    fetch https://dl.fbaipublicfiles.com/vjepa2/vitg.pt "$ckpt/vjepa2_opensource/vjepa2_vit_giant.pth"
    clone https://github.com/facebookresearch/dinov3.git "$workspace/third_party/dinov3"
    if [[ ! -e "$workspace/dinov3" ]]; then ln -s "$workspace/third_party/dinov3" "$workspace/dinov3"; fi
    target="$ckpt/dinov3/dinov3_vitl16_pretrain_lvd1689m-7c1da9a5.pth"
    if [[ ! -s "$target" ]]; then
      if [[ -z "${DINOV3_WEIGHTS_URL:-}" ]]; then
        echo "Set DINOV3_WEIGHTS_URL to the Meta-approved ViT-L/16 LVD-1689M .pth URL and rerun the encoders stage." >&2
        exit 1
      fi
      fetch "$DINOV3_WEIGHTS_URL" "$target"
    fi ;;
  *) echo "Usage: $0 [all|simulators|robocasa|encoders]" >&2; exit 2 ;;
esac
