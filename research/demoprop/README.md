# DemoProp retrieval controls

The [index](../../jepa-wms/evals/simu_env_planning/planning/demoprop.py)
implements the nearest-window search from [DemoProp, Algorithm 1](https://arxiv.org/pdf/2611.25347).
It scans 30-action windows at stride two and compares start and goal keys in
raw proprioceptive coordinates. The early standardized-key pilot used a
different distance and should be reported separately.

Use the benchmark's CEM planner with one of these options.

| Option | Per-plan computation |
| --- | --- |
| `--demo reference` | Ordinary CEM with the same timing and logging |
| `--demo restrict` | Score 100 retrieved sequences once and execute the best |
| `--demo warm` | Replace 100 first-round candidates with demonstrations |
| `--demo warm5` | Use the warm start with five CEM rounds |
| `--demo average` | Average 30 retrieved sequences without model scoring |

Push-T uses 893,345 training windows. Wall uses 19,200 windows. PointMaze
excludes validation trajectories. MetaWorld uses 441,000 windows from the
shared demonstration set. Closed-loop Reach and Reach-Wall execute up to
three of six packed action blocks before replanning. These local runs differ
from the paper's open-loop windows. Keep index construction and goal encoding
separate from planning time, which covers retrieval, any observation encoding
and scoring, and action transfer to the CPU.

From the repository root, run `PYTHONPATH=jepa-wms python -m unittest research.demoprop.test_proposals`.
