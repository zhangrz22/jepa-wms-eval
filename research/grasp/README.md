# GRASP with gradient synchronization

The [planner](../../jepa-wms/evals/simu_env_planning/planning/planning/grasp.py)
adapts the [authors' JEPA-WMs implementation](https://github.com/michael-psenka/jepa-wms-grasp).
Select `--planner grasp` in the benchmark. The [fixed configuration](planner.yaml)
initializes actions to zero and interpolates visual states between start and goal.
It makes 500 joint Adam updates. Every 50 updates, it runs another 50 action
updates on a full autoregressive rollout, for 500 synchronization steps overall.
A smoke run reduces both budgets and cannot measure full-run latency.

One-step transitions run in parallel across time. They detach state inputs and
reuse the initial proprioception. Synchronization propagates proprioception and
optimizes terminal visual error. The CEM objective's proprioceptive weight does
not enter this loss. The implementation covers the linear schedule and gradient
synchronization variant. Compare environment success and complete planning
times at the same horizon and task settings.

From the repository root, run `PYTHONPATH=jepa-wms python -m unittest research.grasp.test_grasp`.
