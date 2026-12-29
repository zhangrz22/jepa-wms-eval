# Results by source

| Evidence | What can be checked | Start here |
|---|---|---|
| Paper, RTX 3090 | Nine planners × eight settings. Recompute the table and chart from the supplied aggregate CSV. The original per-call logs are missing. | [Poster and reported results](../paper/) · [Protocol audit](../docs/RESEARCH_HISTORY.md) |
| Earlier method comparison | Paired episode logs, manifests, summaries and the evaluation draft. Includes a separate AMD study. | [December 14](2026-12-14/) · [Summary](2026-12-14/summary.csv) · [Episodes](2026-12-14/episodes.csv) |
| iCEM and compute budgets | Candidate reuse, population size, early handoff, refinement length and retry decisions | [December 15](2026-12-15/) · [iCEM pairs](2026-12-15/val96_seed1_r8/pairs.json) · [Budget studies](2026-12-15/adaptive/) |
| Follow-up validation | Calibration, independent timings and nine-step replication. Seven cross-run differences are documented. | [Replay study](2026-12-15/branches/) · [Discrepancies](2026-12-15/branches/cross_run_differences.json) · [Rebuild the summaries](2026-12-15/branches/REPRODUCE.md) |
| Additional controls | Partial and completed runs with separate denominators | [Supplementary baseline tables](../docs/BASELINE_SUPPLEMENT.md) |

Run these checks at repository root. The two archives use different working directories for their recorded paths.

```bash
python paper/verify.py
sha256sum --quiet -c results/2026-12-14/SHA256SUMS
(cd results/2026-12-15 && sha256sum --quiet -c SHA256SUMS)
```

Keep timings separate across hardware, precision, guidance and task manifests. The [comparison guide](../spar/#timing-and-records) distinguishes per-call latency from whole-episode time.
