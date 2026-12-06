# Push-T action-band exchange

Fixed diagnostic before scoring hybrids. Use the 24 archived dense DINO-WM training tasks in the pusht_recovery development manifest, at rounds 1, 5, 10 and 20. Shuffle the top 32 distinct candidate indices into 16 disjoint pairs with a fixed seed; order each by original model cost. Use pairs 0–7 for choosing a frequency band, and 8–15 for testing. Swap both directions in each orthonormal temporal DCT band (indices 0–2, 3–9, 10–29). Replay both parents and all six hybrids from the original simulator state. Lower model cost is better. Physical error is the maximum of the position and wrapped angle errors normalized by their official success thresholds; below one means success.

Choose the band that most often reverses the parent ordering in the first eight pairs (ties resolved towards lower frequency). Compare held-out reversal rates with always choosing low frequency and with uniform random band selection (exact expectation). Also compare the model-best among the two parents and two chosen-band hybrids against the better-model-score parent in actual physics. Report task-clustered paired bootstrap intervals (50,000 draws). Advance adaptive search if both the reversal advantage over fixed low and the mean physical error reduction versus the parent have positive lower 95% bounds. Otherwise report diagnostic results without claiming online acceleration. Archived dense pools differ from iCEM search pools.

From the repository root, activate the evaluation environment and set JEPAWM_DSET, JEPAWM_CKPT and DINOV2_LOCAL_REPO to the same assets used in the original capture. Run each slot once:

```bash
python research/band_swap/measure.py CAPTURE_DIR OUTPUT_DIR --gpu 0 --slot 0 --slots 1
python research/band_swap/analyze.py OUTPUT_DIR
```

CAPTURE_DIR must contain task_0000 through task_0023 with pools.npz (actions and costs) and result.json (start/goal hashes). A single slot handles all tasks; for multiple GPUs assign unique slots and use the same total slot count. The analysis resamples whole tasks, preserving within-task dependencies.
