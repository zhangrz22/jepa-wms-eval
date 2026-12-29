# iCEM search budgets

The [planner](../../jepa-wms/evals/simu_env_planning/planning/planning/icem.py)
adapts [Pinneri et al.](https://proceedings.mlr.press/v155/pinneri21a.html)
and the [reference implementation](https://github.com/martius-lab/iCEM/blob/98c1c1fe2bfc94a87e4658b6c793f4e81bc30203/icem/controllers/icem.py)
to packed actions. For the standalone benchmark use `--planner icem` and
`--icem-profile balanced` or another profile below.

| Profile | Initial samples | Rounds | Decay divisor | First plan evaluations |
| --- | ---: | ---: | ---: | ---: |
| [original](planner.yaml), 30-round CEM task | 300 | 30 | 1.25 | 1,742 |
| [original](planner.yaml), 15-round CEM task | 300 | 15 | 1.25 | 1,442 |
| [fast](fast.yaml) | 150 | 8 | 1.50 | 449 |
| [initial150](initial150.yaml) | 150 | 16 | 1.35 | 682 |
| [balanced](balanced.yaml) | 240 | 16 | 1.35 | 994 |

The default `original` profile inherits the task budget. Other profiles overlay
[common settings](planner.yaml). Each round retains ten elites and reuses three
scores on the same observation. The next population has at least 20 new samples.
Counts exclude cached scores. A later plan may rescore three shifted sequences
under a fresh observation. Episode boundaries clear the cache.

Noise follows a power spectrum with exponent two along physical time before
action packing. Push-T uses relative displacement. The other supported tasks
clip to the normalized equivalent of physical actions in [-1, 1]. Report
Reach-Wall runs with `JEPA_REACH_GUIDE=1` separately. The guide changes executed
actions. The paired `icem_ref` control and the standalone `balanced` profile
have different budgets.

From the repository root, run `PYTHONPATH=jepa-wms python -m unittest research.icem.test_planner`.
