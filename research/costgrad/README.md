# COSTGRAD token selection

This [independent implementation](../../jepa-wms/evals/simu_env_planning/planning/costgrad.py)
follows [Algorithm 1 and Appendix B](https://arxiv.org/pdf/2610.10274v1)
on released single-view checkpoints. For each planning call, it probes the
latest 16 × 16 visual grid with zero action and proprioception in normalized
coordinates. It ranks locations by the squared gradient norm of one-step
visual goal error. CEM uses the selected positions throughout the rollout
and restores the actual proprioception.

With CEM, use `--selector costgrad --tokens 128` or the equal-budget
`--selector random --tokens 128` control. Random sampling uses an independent
generator. `--selector full` retains all 256 locations. `--anchors` replaces
a fraction of selected locations with random ones for coverage. Report
`--hand-guidance` separately on Reach-Wall because it changes executed actions.

DINO-WM keeps absolute embedding indices. JEPA-WM preserves the original
rotary positions. Both rebuild the causal mask on the compressed grid.
Before timing COSTGRAD, an all-token check compares two zero-action rollouts
to the dense path. `--diagnose` adds a first-observation check.
`--audit-ranks` compares candidate rankings at the start of each episode
and exits before execution. Those records cannot establish task success.

From the repository root, run `PYTHONPATH=jepa-wms python -m unittest research.costgrad.test_selector`.

[Rank diagnostics and stopped trials](DIAGNOSTICS.md) cover the initial pools for four settings.
