# SPAR protocol and comparison planners

The [launcher](../jepa-wms/scripts/benchmark.py) resolves a task YAML and the [planner options](../jepa-wms/scripts/planner_options.py). The [five-round configurations](protocol.py) keep the paper settings separate from older experiments. Use `--print-config` to inspect the effective budget.

## Reading the implementation

Start with [protocol.py](protocol.py) for the five-round overrides. [sampling.py](sampling.py) operates on physical controls. [planner.py](planner.py) tracks candidate costs, Adam updates, selection and retry. [agent.py](agent.py) adapts the planner to the simulator. The compiled predictor paths are separate for [DINO-WM](predictors/dino_wm.py) and [JEPA-WM](predictors/jepa_wm.py).

To inspect the complete configuration without starting a GPU job, run this from the repository root.

```bash
bash jepa-wms/scripts/benchmark.sh pusht dino-wm --planner spar --print-config
```

## A planning call

1. **Search in physical time.** Each model step packs five actions. At horizon six, reshape each trajectory to 30 physical steps before [Fourier filtering](sampling.py). Apply amplitude proportional to inverse frequency, cap the DC bin at the first positive frequency, and normalize variance. Samples stay independent across candidates. Score the incoming mean and `N − 1` random draws, then refit coordinatewise mean and sample standard deviation from the best `K`. Run five rounds per attempt.
2. **Optimize actions.** Batch eight paths. Start the final elite mean and the best sample at each of 0.020, 0.045 and 0.075, the second sample at 0.045 and the third at 0.075. Keep the model frozen. Ten Adam updates use β₁ = 0.9, β₂ = 0.99, ε = 10⁻⁸, gradient norm cap 5 per trajectory and cosine decay to 10% of the starting rate. Compare all eleven iterates including both endpoints.
3. **Check the selected path.** Score eight neighbors of the lowest-cost iterate with independent Gaussian noise of standard deviation 0.04. If their average cost exceeds the best iterate from the three mean-initialized paths, use that mean-derived iterate. The selected score is the retained trajectory's own cost.
4. **Retry once.** Let `b` be the minimum cost of round one. If `b > 0` and `selected_cost / max(b, 1e-6) > 0.45`, start over from zero with fresh samples. Keep the better of the two selected plans. There is no second retry.

| Task | N / K | Scores per attempt | Maximum scores | Execution |
|---|---:|---:|---:|---|
| Push-T, PointMaze, Wall | 300 / 10 | 1,596 | 3,192 | one plan, 96 episodes |
| Reach-Wall | 150 / 5 | 846 | 1,692 | seven calls per episode, 48 episodes |

The score count is `5N + 11 × 8 + 8`. This omits the cost of backward passes and cannot predict elapsed time by itself. Both predictors use initial scale one. For the manuscript profiles we map physical limits [−1, 1] through the dataset preprocessor for bounded tasks and apply them to samples, updates and neighbors. Push-T uses relative displacement. This implements the text's projection convention, which remains unconfirmed for the historical runs.

[Search and refinement](planner.py) · [Agent, warm-up and timing](agent.py) · [CPU budget and projection checks](tests/test_protocol.py)

## Choosing a comparison

Append the options below to `bash jepa-wms/scripts/benchmark.sh pusht dino-wm`. For guided closed-loop comparisons change the dataset to `metaworld` and add `--variant reach-wall --hand-guidance`. The two paper profiles enable this automatically on MetaWorld. Feedback uses the current and target hand position to blend translation toward a proportional correction near the goal. The gripper command is unchanged. This controller changes executed actions and should be shared by both arms.

| Name | Options | Interpretation |
|---|---|---|
| SPAR | `--planner spar` | Written FP32 five-round protocol |
| SpecCEM-5 | `--planner spar-short` | Matched width, projection and search, return final mean |
| SpecCEM | `--planner optcem-spectral` | Full CEM-Opt budget with temporal noise |
| CEM-Opt | `--planner optcem` | Compiled predictor, terminal-only scoring, reduced diagnostics |
| Original CEM | `--planner original-cem` | Native FP32 CEM with mean diagnostics and timing |
| iCEM | `--planner icem --icem-profile original` | [Schedule variants](../research/icem/profiles.md) include `balanced` from an earlier 3090 study |
| MPPI | `--planner mppi` | Top-ten weighting, scale 2, temperature 0.5 |
| GradCEM | `--planner gradcem` | [100 proposals, 20 elites, ten rounds](../research/optcem/gradcem.py) |
| COSTGRAD | `--selector costgrad --tokens 128` | [Sparse token selection](../research/costgrad/) included in timing |

Original CEM, CEM-Opt, SpecCEM and MPPI use 300/10 and 30 rounds open loop or 15 on Reach-Wall. To reproduce only the short open-loop timing sample, add `--timing-four` to Original CEM. A fresh full comparison should retain all 96 calls.

`python paper/commands.py` prints the 72 single-GPU commands for a fresh comparison. The default uses the original iCEM profile. Use `--method iCEM --icem-profile balanced` to list the historical alternative. The precise iCEM schedule behind the supplied table still needs confirmation.

## Other configurations

- `--planner fixed-hybrid` and `--planner spectral-short` retain the legacy JEPA-WM open-loop width of 150/5 and the original clipping configuration. `--planner adaptive` uses the earlier [FP32 adaptive agent](../research/adaptive3090/agent.py). On Push-T with JEPA-WM, `--pusht-profile std80` replays the tuned initial scale. [MetaWorld sweep](../research/adaptive3090/SWEEP.md).
- [CEM-GD](../research/optcem/cem_gd.py) uses `--planner cem-gd`. Its first five rounds score 3,000 candidates each in chunks of 300. Replans shift the previous solution and use ten candidates per round. It refines with a line search. The archived study has no completed comparison table for this port.
- [GRASP](../research/grasp/) and [DemoProp](../research/demoprop/) remain available as separate controls. [Supplementary results](../docs/BASELINE_SUPPLEMENT.md) distinguish interrupted, missing and completed runs.

## Timing and records

Under `$JEPAWM_LOGS/<dataset>/<model>/<timestamp>/` keep `run.json` alongside the resolved variant YAML and `simu_env_planning/<variant>/`. The manifest includes command options, commit where available, tracked-change flag, Python and Torch versions and GPU model. The instrumented agents append to `planning-<rank>.jsonl`. Count one `success` per episode and one `plan_s` per planning call. Keep episode wall times separate from synchronized planning times. The evaluator writes `eval.csv` for aggregate task outcomes.

SPAR warms each new horizon outside the timer, restores the sampling state and times observation encoding through action return including the optional retry and hand feedback. Exclude simulation, goal encoding and compilation. Never pool seven replans as independent episodes. For comparisons retain the full records, including failed episodes. Check that the GPU, seeds, task manifests, precision and feedback match before claiming paired effects. See the [original engineering pilot](../research/optcem/PILOT.md).
