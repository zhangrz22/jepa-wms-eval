# Paired experiments and offline analysis

Use the [simulator launcher](../jepa-wms/scripts/benchmark.py) for the paper protocol. The scripts here reproduce earlier controlled studies on fixed inputs. In these scripts `--arms main` means the historical adaptive policy selected in [main_method.py](main_method.py). It has a different budget from `--planner spar`.

| Stage | Code | Records and instructions |
|---|---|---|
| Match tasks, starts and seeds | [Manifest builder](manifests.py), [input checks](verify_main_inputs.py) | [Frozen manifests](../results/2026-12-14/evidence/manifests/) |
| Compare planners on identical episodes | [Interleaved runner](compare_plans.py), [Push-T](paired_eval.py), [MetaWorld](paired_eval_mw.py) | [Acceptance criteria](../docs/ACCEPTANCE.md) and [paired results](../results/2026-12-14/) |
| Recompute success and timing | [Paired statistics](audit_plans.py), [acceptance report](acceptance.py) | [Episode and summary exports](../results/2026-12-14/README.md) |
| Evaluate adaptive budgets and iCEM | [Decision analysis](decision_study.py) | [Ablations](../results/2026-12-15/adaptive/) |
| Check whether another update or restart helps | [Replay](branch_replay.py), [audit](branch_report.py), [timing](branch_timing.py), [transfer](branch_transfer.py) | [Reproduction commands and known discrepancies](../results/2026-12-15/branches/REPRODUCE.md) |

The [configuration templates](configs/) also supply shared defaults to the [paper protocol](../spar/protocol.py). A template alone does not specify the final budget. Inspect the resolved YAML with `--print-config`. New outputs belong under `JEPAWM_LOGS`. Keep the dated archives unchanged.
