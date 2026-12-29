# SPAR · Poster and reported results

[View the original poster (PDF, 2.9 MB)](poster.pdf) · [Download the table](planning-results.csv) · [Check the numbers](#recompute-the-aggregates)

The [summary CSV](planning-results.csv) preserves the 3090 results as supplied, including the timing sample sizes. Its 72 rows cover nine planners and eight task–predictor pairs. The counts, rates and times match Tables 1, 2 and 4 in both manuscript versions. This check establishes the arithmetic and the identity of the source data. The available materials lack the per-call logs needed to verify which planner produced each cell.

## Recompute the aggregates

Run from the repository root with Python 3.8+ and the standard library. No GPU, checkpoints or network access are required.

```sh
python paper/verify.py
python -m unittest paper.test_verify
```

The [verifier](verify.py) checks the poster and CSV digests, unique keys, episode and timing denominators, Table 4 counts, rounded averages and reported speedups. It also prints the implied speedups for the ablations. To compare privately held originals, run `python paper/verify.py --sources "$SOURCE_DIR"` with all three original files in that directory. This optional step checks the three SHA-256 digests and compares the ZIP member with the checked-in CSV byte for byte.

| Reported planner | Successes | Macro success | Time per call¹ | Ratio vs. CEM-Opt |
|---|---:|---:|---:|---:|
| Original CEM | 480/672 | 70.70% | 109.48 s | 0.56× |
| CEM-Opt | 481/672 | 70.83% | 61.11 s | 1.00× |
| iCEM | 525/672 | 76.56% | 14.39 s | 4.25× |
| SpecCEM | 579/672 | 85.16% | 60.90 s | 1.00× |
| SpecCEM-5 | 469/672 | 70.44% | 7.81 s | 7.83× |
| SPAR | 579/672 | 85.16% | 11.64 s | 5.25× |

¹ Time is the geometric mean of the eight within-setting median call times. Divide the baseline's geometric mean by the planner's before rounding. SPAR's reported ratios are 9.40× against Original CEM (includes engineering changes), 5.25× against CEM-Opt, 1.24× against iCEM and 5.23× against full SpecCEM. iCEM was faster on all four DINO-WM tasks and SPAR was faster on all four JEPA-WM tasks.

- **Success** gives each setting equal weight. For SPAR, pooling episodes gives 579/672 = 86.16%. Averaging the eight rates gives the reported 85.16%.
- **Open loop** covers Push-T, PointMaze and Wall, 96 episodes each per model. The CSV records **4 timed calls per setting** for Original CEM despite the text's blanket 96-call statement. The other planners have 96 timed calls per setting.
- **Closed loop** covers Reach-Wall with hand guidance, 48 episodes and 336 calls per model and planner. Each episode contributes one success flag. Per-episode latency requires the original call traces.

## What changed between versions

The source archive contains an earlier manuscript. The standalone submission revises the figures and the 21-scene Push-T analysis. Its Table 3 stops **before** neighborhood selection. The poster summarizes six main planners, omits COSTGRAD, and includes the four ablation rows. The poster is included in its original form. The two manuscripts carry a distribution notice and remain outside the repository, along with the source bundle.

| Decision on the same search, restarts disabled | Success | Source |
|---|---:|---|
| Final elite mean | 13/21 | Both manuscripts |
| Best final sample | 16/21 | Both manuscripts |
| Best refined iterate | 17/21 | Both manuscripts |
| After neighborhood check | 16/21 | Earlier manuscript only |

The submission reports 14 lower, two unchanged and five higher position errors after refinement relative to the lower-cost starting plan. This measures a different outcome from binary success. The CSV excludes these instrumented replays, and the original scene records were unavailable for independent verification.

## Before claiming replication

- **Search length.** Both manuscripts specify five rounds per attempt. In the six open-loop cells, four reported success/time pairs match the historical adaptive variant and two match the fixed variant. Matching aggregates alone cannot identify the jobs. Check the initial round count separately from any five-round retry.
- **Width and scale.** The appendix gives 300 candidates, 10 elites and unit initial scale for both open-loop models. The historical 3090 short-search configuration uses 150/5 for JEPA-WM. Its adaptive Push-T sweep selected scale 0.8 on the first 24 of 96 cases. Confirm the settings, episode split, action bounds and restart flag from run manifests. Full CEM and SpecCEM use 30 rounds open loop and 15 on Reach-Wall, which the poster abbreviates to 30.
- **Baselines.** Earlier summaries give 70/96 on Push-T JEPA-WM and 83/96 on Wall DINO-WM for iCEM. The supplied table gives 58/96 and 77/96 at the same median times. Reconcile episode IDs and success labels before interpreting the margin. Keep new runs separate from this frozen table.

The [legacy draft](../docs/archive/ICML_DRAFT.md) specifies the reduced `balanced` iCEM schedule. The later text refers to the reference schedule. See the [row comparison](../docs/RESEARCH_HISTORY.md) before attributing results to a profile. [Fresh comparison commands](commands.py) use full timing samples for every method, with `--icem-profile original` unless explicitly changed.
