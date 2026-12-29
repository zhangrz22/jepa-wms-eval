# Push-T decision replay

This is a 21-scene diagnostic on DINO-WM. It holds the sampled population fixed and disables restart. It records the final mean, best final sample, best refined path and selected plan. Comparing these choices tests whether a lower predicted cost translates to better execution.

The earlier manuscript reports 13, 16, 17 and 16 successes respectively. The standalone submission reports the first three. See [the version notes](../../paper/#what-changed-between-versions). The original 21 per-scene JSON files were unavailable. The [historical decisions figure](../../docs/archive/figures/push-decisions.png) and [cost figure](../../docs/archive/figures/refinement-cost.png) accompany the [earlier study](../../docs/archive/ICML_DRAFT.md).

Run from the root with a dedicated idle GPU and the [simulator environment](../../docs/SETUP.md). The last command writes new figures to the output directory. Instrumentation and extra simulator rollouts invalidate latency comparisons.

```bash
export JEPAWM_LOGS="$PWD/logs/decision-replay-$(date +%s)"
mkdir -p "$JEPAWM_LOGS"
python -m research.paper.trace 0 1
python -m research.paper.selection "$JEPAWM_LOGS"
```

The replay uses [the development manifest](../../results/2026-12-14/evidence/manifests/pusht_dev21.json). Arguments `0 1` select rank zero of one process. A changed ordering of the eight Adam paths requires corresponding changes to the [capture checks](trace.py) and [analysis](selection.py).

## Earlier adaptive study

[The old table audit](audit.py) is only for the historical directory layout. With NumPy, Matplotlib and the original single-rank logs, run `python -m research.paper.audit "$RECORDS" --hybrid "$RUN_PREFIX" --output "$JEPAWM_LOGS/frontier.png"`. The prefix is the adaptive run directory name. The audit requires one complete log for each method and setting. It checks population counts and reports first-pass rounds separately from retries. It cannot regenerate the final submission from the supplied summary. Use the [standalone CSV verifier](../../paper/) for that table.
