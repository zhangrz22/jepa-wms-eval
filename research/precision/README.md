# Scoring precision in frozen Push-T planning

Fixed before measuring outcomes. Use 16-round colored iCEM and its original seeds and objectives in all arms. On 20 development tasks compare the reference, exact reuse of the three carried elite scores (45 saved full evaluations per decision), FP16 autocast predictor rollouts with FP32 objective, and a two-stage arm rescoring the best 20 approximate candidates per iteration in original precision before selecting ten elites. Hypothesis: cheaper broad scoring suffices for search; exact rescoring matters only if precision-sensitive ranking errors change decisions. Compare synchronized wall latency and simulated success. Weight files, encoder and final objective remain in their original precision. Count cache hits, FP16 and reference-precision candidate evaluations. Verify cached action identity empirically because changing GPU batch shape can change numerical output.

Run the two precision variants on the fixed 96 validation segments if either is >=1.15x faster than the reference on development and loses at most two successes. Include the FP32 cache if it saves at least 5% and all development action hashes match. Judge practical confirmation against fixed16 by paired median speed >=1.15x and trajectory-bootstrap 95% lower bound of success difference above −3 points. Also report exact gains/losses, speed dispersion, and per-task data. Resolved degree of confidence applies to this configuration and GPU only.

On validation the 16-round baseline is remeasured in the same job and task order is rotated. Independently audit its action against the previous archive. Bootstrap speed ratios by whole trajectory as a timing sensitivity check. FP16-only refers to autocast eligible operations; stored weights, FFT proposals and elite updates remain unchanged. Exact rescoring is additional work on 320 candidate sequences.

Secondary ranking diagnostic: evaluate FP16 on all 300 candidates from rounds 1,5,10,16 in 24 archived dense development tasks. Check whether the FP16 top 10 or top 20 includes the original-precision top ten; audit original cost on three candidates per pool. These are fixed dense pools, distinct from online iCEM trajectories.

From the repository root with the normal JEPAWM_DSET, JEPAWM_CKPT and DINOV2_LOCAL_REPO variables, run each assigned GPU slot:
```bash
python research/search_variants/run_variants.py OUTPUT --gpu GPU --slot SLOT --slots N --precision
python research/precision/report.py OUTPUT
```
For validation supply --precision --confirm FILE to the same runner, use OUTPUT/validation, and populate FILE with a JSON list containing fixed16 and the methods from OUTPUT/advance.json. Run report.py OUTPUT --validation. For the fixed-pool diagnostic use ranks.py CAPTURE_DIR OUTPUT --gpu GPU. Development and validation outputs contain per-task action hashes, physical results and measured seconds. Here all tasks ran on their original card (slot = task ID modulo 10).

A wholly concordant success sample makes the empirical paired bootstrap degenerate. Treat the bootstrap pass flag as inconclusive in that case and report observed action equality directly. For zero harmful flips, report the one-sided 95% exact upper bound on the probability of *any harmful flip in a source trajectory*, assuming independent representative trajectory clusters; this is not a precision guarantee on future episodes. The primary evidence is 96 new head-to-head decisions on the established validation manifest; historical baseline hashes are used only for audit.

After the development result (20 identical rerank action hashes, 1.61×), freeze a transportability check: if rerank matches at least 95/96 action hashes and exceeds 1.15× paired speed in the main study, run unchanged top-20 rescoring on the earlier 42-task Push-T/DINO, Push-T/JEPA and PointMaze/DINO manifests. Audit against their original card/frames/seeds and compare against archived fixed16 actions and decision times. Report each combination separately.

Transfer reproduction uses `research/search_variants/transfer.py OUTPUT HISTORICAL_42 --gpu GPU --precision` for each original GPU, then `research/precision/transfer_report.py OUTPUT HISTORICAL_FIXED16_TRANSFER`. These transfer timings use archived fixed16 decisions on the same cards, rather than same-session controls.
