# CEM execution and gradient baselines

The [FP32 pilot](PILOT.md) compares native and optimized CEM on four Push-T scenes per predictor. The [shared agent](../../spar/agent.py) handles warm-up and timing. Use the [planner table](../../spar/#choosing-a-comparison) to choose a benchmark profile.

- [GradCEM](gradcem.py) refines elites inside CEM. Its [test](test_gradcem.py) compares microbatch and full-population updates.
- [CEM-GD](cem_gd.py) refines the best plan after CEM. Its [test](test_cem_gd.py) checks warm starts, projection, line search and budget.
- [MPPI regression](test_mppi.py) checks the optimized path against the original planner.

The five-round proposal policy, spectral sampling and Adam refinement now live in [SPAR](../../spar/).
