# Push-T paired CEM test

Use one idle RTX 3090 per model. Each command runs four pairs and refuses to overwrite an existing model record.
Use a new run name for another trial.

```bash
bash research/optcem/run.sh pilot1 8 dino-wm
bash research/optcem/run.sh pilot1 9 jepa-wm
python research/optcem/report.py /data3/zhangrongzhou/world-model/optcem/pilot1
```

Use the first four entries of pusht_dev21.json with the same episode and planning seeds in both arms.
Alternate arm order. Both use FP32 without TF32, 300 samples, 10 elites, 30 iterations, horizon 6.
The reference keeps native predictor settings and per-round statistics and diagnostic rollouts.
The optimized arm calls the compiled fast predictor, returns the last frame and omits unused diagnostics.
It uses the same CEM implementation, including the mean candidate, clipping, momentum and random draws.

Before each pair, compare one shared 300-candidate batch. Stop for relative feature L2 error above
0.001, cost mismatch beyond torch.allclose(rtol=0.001, atol=0.00001), or fewer than nine shared elites.
Time CUDA-synchronized agent.act, including current encoding and CPU action return. Exclude initial
compilation during the check, goal encoding and simulator replay. Peak allocated memory includes
resident weights of both paths. Record both simulator outcomes and final action differences.
Report paired median speedup. Four development pairs cannot establish noninferiority or stable tail latency.

## Full local evaluation

Run `bash research/optcem/benchmark.sh --check-all` to check the ten combinations.
Run `bash research/optcem/launch.sh` for automatic placement on idle RTX 3090s 6–9.
Use `python research/optcem/status.py /data3/zhangrongzhou/world-model/optcem/fp32-v1`
to inspect progress. The lock prevents duplicate launches. Each failed job is requeued once.
Restarting skips completed groups and restarts unfinished ones from episode zero.

This queue measures optimized CEM only using the local single-rank benchmark protocol.
The three open-loop datasets use 96 episodes each per model. Each MetaWorld variant
uses 48 episodes per model with seven calls per episode, 15 rounds per call, and no
extra hand feedback. Before timing a new horizon, compare native and fast scores on
one shared candidate bank using a cloned CUDA generator. The numerical check and
compilation are outside planning time but included in the first affected episode.

## Fixed-budget spectral ablation

From the worktree root, select the first module only with `optcem-spectral`.
The baseline `optcem` uses independent innovations. Both use FP32, 300 samples,
10 elites and 30 iterations (15 for MetaWorld). The spectral arm filters the same
draws along physical time before scaling them by CEM standard deviations.
FFT work is included in planning time after warmup. No early exit, Adam,
restart or additional MetaWorld guidance is enabled.

```bash
OPTCEM_METHOD=optcem-spectral bash research/optcem/benchmark.sh --check-all
bash research/optcem/benchmark.sh pusht dino-wm --planner optcem-spectral --smoke
OPTCEM_METHOD=optcem-spectral bash research/optcem/launch.sh
OPTCEM_METHOD=optcem-spectral python research/optcem/status.py /data3/zhangrongzhou/world-model/optcem-spectral/fp32-v1
```

The first command checks both samplers on CPU and verifies local task assets.
The third launches all ten jobs on idle GPUs 6–9. Compare success counts and
planning p50/p95 against optcem on matching episodes. This arm tests whether
the proposal distribution improves decisions at fixed rollout budget.

## MPPI baseline

Use the repository's top-k MPPI variant with its default initial standard deviation
2.0 and inverse-temperature multiplier 0.5. Each iteration weights the ten lowest-cost
samples by exp(−0.5 × cost) after subtracting the minimum cost. The final output is
sampled from the last weighted elites. We explicitly use eval_mode=True to suppress
additional exploration noise after selection. We skip per-round diagnostic predictions.
Run the CPU regression with PYTHONPATH="$PWD:$PWD/jepa-wms" python -m research.optcem.test_mppi.

The FP32 predictor, horizon, population size, rounds, and timing protocol match CEM-Opt.
The MPPI implementation uses its own noise scale and does not apply CEM's clipping loop.

```bash
OPTCEM_METHOD=mppi bash research/optcem/benchmark.sh --check-all
OPTCEM_METHOD=mppi OPTCEM_GPUS=0,1,3,4,6,7,8,9 bash research/optcem/launch.sh
OPTCEM_METHOD=mppi python research/optcem/status.py /data3/zhangrongzhou/world-model/mppi/fp32-v1
```

## GradCEM on frozen JEPA-WMs

We follow the [authors' implementation](https://github.com/homangab/gradcem/blob/02a8b36269704ab7e4c1207b6420cc788286fd67/mpc/gradcem.py)
and the 100/20/10 configuration in their main.py. The [L4DC paper](https://proceedings.mlr.press/v120/bharadhwaj20a.html)
uses 20/4/10 in its toy experiments. Algorithm 1 describes SGD and rescoring after the update.
The released code uses RMSprop (lr 0.1), ranks by pre-update returns, fits a diagonal
Gaussian to the updated elites with population variance, and replaces the bottom 80
while preserving RMSprop state by population slot. It returns the updated sequence
at the highest pre-update return in the final round. We retain these implementation choices.

We minimize the released terminal objective on frozen models in FP32. The gradient norm
limit of 1 applies to each packed model-step action vector. The horizon and executed
prefix follow each environment. Each planning call evaluates 100 candidates over
10 rounds, with one gradient update per round. Microbatches of 10 bound peak memory.
All gradients are assembled before updating the population. Each call therefore
includes 1,000 scored trajectories and 100 microbatch backward passes. Compare measured
time and success, since this differs from the CEM budget. No hand-position feedback
or spectral prior is added. The smoke flag uses one episode with the full GradCEM budget.

From the worktree root in the jepa-wms environment:

```bash
PYTHONPATH="$PWD:$PWD/jepa-wms" python -m research.optcem.test_gradcem
OPTCEM_METHOD=gradcem bash research/optcem/benchmark.sh --check-all
OPTCEM_METHOD=gradcem OPTCEM_GPUS=0,1,3,4,6,7,8,9 bash research/optcem/launch.sh
OPTCEM_METHOD=gradcem python research/optcem/status.py /data3/zhangrongzhou/world-model/gradcem/fp32-v1
```

## Five-round open-loop controls

Run `OPTCEM_METHOD=ablation OPTCEM_GPUS=6,7,8,9 bash research/optcem/launch.sh`.
Check with `OPTCEM_METHOD=ablation python research/optcem/status.py /data3/zhangrongzhou/world-model/ablation/fp32-v1`.
Both controls use the same FP32 predictor, six-step horizon and correlated proposals.
DINO-WM draws 300 sequences and retains 10, JEPA-WM draws 150 and retains 5.
Spectral-Short returns the CEM mean after five rounds. Fixed-Hybrid disables both
adaptive handoff tests, switches after five rounds and retains the ten Adam steps,
neighborhood test and optional retry. A retry adds five CEM rounds and ten Adam steps.
Compare each control to the existing liumq3090 FP32 runs. The controls share an
initial round count, not a guaranteed latency budget. Only GPUs 6–9 are eligible.

## CEM-GD paper adaptation

Use planner name `cem-gd`. This path follows [Huang et al., Algorithm 1 and Section 3](https://arxiv.org/abs/2112.07746).
It is separate from GradCEM. We take five rounds, a 10% elite fraction, truncated Gaussian sampling,
0.1 moment retention and best-across-rounds selection from the
[optimizer](https://github.com/KevinHuang8/CEM-GD/blob/9c7668264e40904d679e4f22f214a4d7951ce3a4/mbrl/planning/gradient_optimizer.py)
and the corresponding PETS notebook. The paper takes precedence where the release differs.
In particular, we use projected gradient descent instead of the release's custom Adam.

- At each new goal start at zero with unit proposal variance. Score 3,000 candidates in each of
  five rounds, using chunks of 300. Keep 300 elites per round. This totals 15,000 CEM scores
  before refinement, compared with 9,000 for the full open-loop CEM reference.
- On replanning, shift the previous solution by the executed prefix and repeat its last block
  to fill the horizon. Score ten candidates and retain one per round for 50 CEM scores.
  Open-loop tasks never enter this cheaper regime.
- Refine the best single sequence for up to ten updates. Reset the step size to 0.01 each update,
  multiply it by 0.67 on rejection, and stop after eight unsuccessful trials. Accept only strict
  decreases in the frozen terminal objective. Score the returned plan again.
- Retain JEPA-WMs action bounds, packed horizon, objective, execution prefix and episode protocol.
  This adapts the original 45-step control experiments to the local tasks. The agent uses FP32,
  checks predictor agreement before timing, and logs CEM counts, trial and backward counts,
  costs, peak allocation and synchronized per-call latency.

From the worktree root in the jepa-wms environment, these checks do not launch evaluations.

```bash
PYTHONPATH="$PWD:$PWD/jepa-wms" python -m research.optcem.test_cem_gd
OPTCEM_METHOD=cem-gd bash research/optcem/benchmark.sh --check-all
```

To run later, use `bash research/optcem/benchmark.sh pusht dino-wm --planner cem-gd --smoke`
for one episode. The ten-setting queue uses
`OPTCEM_METHOD=cem-gd OPTCEM_GPUS=0,1,2,3,4,5,6,7,8,9 bash research/optcem/launch.sh`.
PointMaze requires a physical index below eight due to mujoco-py.
