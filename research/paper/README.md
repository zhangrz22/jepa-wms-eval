# Reproducing the manuscript figures

Run from the repository root in the jepa-wms Python environment with PyTorch, NumPy, Matplotlib and the Push-T simulator installed. The [evaluation guide](../optcem/README.md) describes benchmark jobs. The paper compares archived runs from separate worktrees, including iCEM balanced and the FP32 hybrid. The audit expects access to those records. This directory contains no weights, datasets or raw run logs.

## Audit completed runs

```bash
python research/paper/audit.py /data3/zhangrongzhou/world-model > /tmp/paper-audit.txt
python research/paper/check.py /tmp/paper-audit.txt
```

The argument is a directory containing optcem, optcem-spectral, icem, mppi, gradcem, liumq3090 and ablation. The audit uses balanced-v1 for icem and fp32-v1 for the other folders. It prints the cells for Tables 1, 2, A1 and B1 and regenerates Figure 1. It takes the latest single-rank planning file per setting. Preserve that snapshot before adding new jobs. Use the archived JSONL records only with the corresponding benchmark configs.

## Run the counterfactual probe

Set JEPAWM_HOME to the parent containing datasets, checkpoints and third_party/dinov2. Set JEPAWM_PYTHON to the environment interpreter if the default Miniconda path differs. Use an unused output directory. This local launcher considers idle RTX 3090 cards numbered 6 through 9 only.

```bash
export JEPAWM_PYTHON="$(command -v python)"
out="$HOME/world-model/logs/paper-replay-$(date +%s)"
bash research/paper/run.sh "$out"
python research/paper/selection.py "$out"
```

For analysis alone, point selection.py to the saved directory of 21 numeric JSON files. The original run is under ../logs/paper-dev21-20261216 relative to the worktree root. Figures 2 and 3 use all 21 scenes for selection and summary. The trajectory panel selects the first disagreement in each direction. The probe assumes the eight-path initialization order in hybrid_planner.py. Timings from this probe are invalid for benchmarking because the instrument copies tensors and executes additional simulator rollouts.
