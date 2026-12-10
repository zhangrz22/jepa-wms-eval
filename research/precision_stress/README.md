# Push-T precision stress test

Freeze 100 distinct train-split source trajectories, two planning seeds on each identical segment, four calibration sources and 96 test sources. These sources are held out from earlier planner manifests. Model training independence is unknown. Run 16 rounds of original-precision colored iCEM. In every visited pool record both score vectors and the actual GPU sort order. Primary endpoint is the fraction of test sources missing any original top ten at approximate width 14 across both searches. Compare widths 10, 12 and 20 and stratify by round and pool size. Count a source once for uncertainty. Calibration-only alarm uses the normalized gap between approximate ranks 10 and 15 divided by the rank 1–30 spread. Smaller gaps predict failure. If calibration has no failures, report the alarm as uncalibrated. Diagnostic double scoring does not measure deployed latency.

## Reproduction

From the evaluation repository, activate the jepa-wms Conda environment and set JEPAWM_DSET, JEPAWM_CKPT and DINOV2_LOCAL_REPO to the local assets. A single idle card can run the complete manifest.

```bash
mkdir -p ../logs/precision_stress
python research/precision_stress/audit.py ../logs/precision_stress --gpu 0 --slot 0 --slots 1
python research/precision_stress/report.py ../logs/precision_stress
```

For multiple cards assign a unique slot per card and pass the same total slot count. Each result records both score arrays and GPU ranking indices at every round, the reference action hash and simulated success. Original precision always controls the next round. Width coverage measures availability of elite members. Numerical reordering after rescoring a smaller GPU batch and downstream action equivalence require a separate deployed run. Pool size follows the round schedule, so this comparison cannot isolate the causal effect of pool size.

## Post-discovery confirmation

The sole top-14 omission in the first test bank was retained elite slot 3. This motivated caching the scores of the three carried elites and using 12 fresh exact evaluations per subsequent round, with a 14-wide first round. Freeze this choice before evaluating confirmation.json, which contains 96 further source trajectories. On each card rotate the order of original precision, fixed14, fixed12, and reuse12. Report per-task action, ordered elites, physical success, paired latency ratios and p95. The primary comparison is reuse12 versus fixed14. Fixed12 controls the fresh rescoring budget except for two first-round candidates. Compare the discovered failure separately and exclude it from confirmation statistics.

Run the four-arm confirmation with the same environment and GPU slot convention.

```bash
mkdir -p ../logs/precision_stress/confirmation
python research/precision_stress/audit.py ../logs/precision_stress/confirmation --deploy --confirm --gpu 0 --slot 0 --slots 1
python research/precision_stress/confirm_report.py ../logs/precision_stress/confirmation
```
