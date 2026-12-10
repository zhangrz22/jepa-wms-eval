# Selective extension of Push-T predictions

Use 36 disjoint train-source segments for development, then 96 fresh segments for confirmation. Each method retains the 16-round colored iCEM update, the same planner seed, and the reuse12 precision correction. The endpoint is synchronized wall-clock time per decision and paired simulator success. Rotate methods within GPU. Test two-step half retention, compare short-goal rank, rank plus normalized change in elite moments, random, direction representatives and a uniform sample count at matched predictor steps. Target at least 15% lower p50 and lower p95 than reuse12. Choose among measured development variants before viewing confirmation results. Report all paired gains and losses and uncertainty in percentage points.

## Reproduce the paired measurements

Use the jepa-wms Conda environment and the repository dataset and checkpoint links. From the repository root run the two-card launcher on idle RTX 3090 devices 8 and 9.

```bash
bash research/selective_extension/two_cards.sh development reuse12 impact-2-50 short-2-50 random-2-50 uniform-2-50 direction-2-50 impact-3-50
python research/selective_extension/report.py ../logs/selective_extension/development development
```

Each row stores the GPU UUID, exact manifest entry, initial and goal frame hashes, action hash, final simulator state and synchronized decision latency. Raw data live outside Git. The comparison script pairs methods by task, checks initial and goal frames and GPU identity, and bootstraps complete trajectory pairs. The first number in each method suffix denotes prefix depth and the second denotes the percentage continued. The uniform-work arm evaluates a random subset of full rollouts with approximately the same number of predictor steps. The direction arm retains angular-bin representatives before filling remaining places. All selective arms include the mean and carried elite slots and reserve a random fraction of remaining places.

## Prior work and experimental attribution

The search uses colored noise and carried elites from iCEM. Keep the proposal generator and update fixed across the timed arms to isolate the effect of selecting continuations. [Pinneri et al., Sample-efficient Cross-Entropy Method for Real-time Planning](https://arxiv.org/abs/2008.06389)

Allocating greater budgets to surviving candidates has a precedent in successive halving and Hyperband. The mechanism tested here uses predicted changes in the elite action distribution to allocate rollout depth. Compare this signal with short-prefix rank at identical depth and retention before attributing benefits to it. [Li et al., Hyperband](https://arxiv.org/abs/1603.06560)

TransPrune studies how token representations change inside vision-language models. Its training-free approach motivates testing internal signals, while our intervention acts on candidate action sequences during planning. [Li et al., TransPrune](https://arxiv.org/abs/2507.20630)

## Predictor work per decision

Across the 16 rounds, full FP16 scoring evaluates 18,414 candidate-steps. Extending half the candidates after depth 2 costs 12,274 candidate-steps. The uniform full-rollout control costs 12,282. At depth 3 the corresponding counts are 13,809 and 13,818. Each also spends 1,164 original-precision candidate-steps on elite correction. These counts exclude the final planner call, observation encoding, GPU batch-shape effects, and selector overhead. The paired wall-clock measurements include those costs.

## Update-impact score

At the prefix, rank candidates by their current goal cost. Standardize each action coordinate over the proposal batch and use the first ten ranked candidates as provisional elites. For each proposal, estimate the effect of replacing the tenth elite using the action displacement and the change in squared distance to the current elite mean. Combine the mean squared displacement with one quarter of the mean squared change, then take the square root. The priority adds one quarter of the resulting influence percentile to the negative prefix-cost rank percentile. This is a proxy for changes in mean and variance. The diagnostic computes actual changes after recovering elites under full-horizon scores.

The selected development arm uses a two-step prefix and 50% retention. Reproduce its frozen confirmation and full-path diagnostics from the repository root using the following commands. Run these commands in sequence with the jepa-wms environment active.

```bash
bash research/selective_extension/two_cards.sh confirmation reuse12 impact-2-50 short-2-50 uniform-2-50 random-2-50
python research/selective_extension/report.py ../logs/selective_extension/confirmation confirmation
bash research/selective_extension/two_cards.sh development audit
python research/selective_extension/mechanism.py ../logs/selective_extension/development/audit
bash research/selective_extension/two_cards.sh confirmation horizon-2-50
python research/selective_extension/report.py ../logs/selective_extension/confirmation confirmation
```

The diagnostic replays each selector on identical pools from an original-precision search, scoring every candidate to six steps. Its conditional elite recall and moment errors describe that reference search path. Deployed approaches can visit different pools after their first divergent update.
