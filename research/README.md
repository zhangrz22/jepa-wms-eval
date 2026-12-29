# Baselines and research studies

For the five-round paper method, start in [SPAR](../spar/). This directory holds alternative algorithms and diagnostics. The [experiment runners](../experiments/) compare methods on shared inputs. The [results index](../results/) separates reported tables from episode logs.

## Comparison planners

| Question | Implementation and evidence |
|---|---|
| How much does predictor optimization save at full budget? | [CEM-Opt pilot and gradient baselines](optcem/) |
| Does reusing scored elites help? | [iCEM profiles](icem/profiles.md) and [paired ablations](../results/2026-12-15/) |
| Which visual tokens affect candidate ranking? | [COSTGRAD](costgrad/) and [rank diagnostics](costgrad/DIAGNOSTICS.md) |
| What if proposals come from demonstrations or jointly optimized states? | [DemoProp](demoprop/), [GRASP](grasp/) and [completion status by setting](../docs/BASELINE_SUPPLEMENT.md) |

## Search, refinement and control

| Question | Study |
|---|---|
| How do different search budgets and starting distributions transfer? | [Search variants](search_variants/), [3090 adaptive agent](adaptive3090/agent.py) and [MetaWorld initialization sweep](adaptive3090/SWEEP.md) |
| Which choice won on identical sampled trajectories? | [21-scene Push-T decision replay](paper/) and [elite branches](elite_branches/) |
| What does temporal correlation change? | [Displacement analysis](mechanism/), [action-band exchange](band_swap/) and [adaptive spectra](adaptive_spectrum/) |
| Can fewer predictions recover the same decisions? | [Candidate screening](pusht_recovery/), [interventions](cem_interventions/) and [selective extension](selective_extension/) |
| When can a cheaper score change the elite set? | [Precision](precision/), [stress tests](precision_stress/) and [boundary rescoring](adaptive_precision/) |

The [research history](../docs/RESEARCH_HISTORY.md) explains what transferred across models, what failed and which studies used different hardware, splits or feedback.
