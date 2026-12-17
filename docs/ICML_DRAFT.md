# From Sampling to Refinement: Fast Planning with Frozen Latent World Models

## Abstract

A single decision with a frozen latent world model can require thousands of predicted trajectories. We study which of these evaluations can be replaced by differentiating through the model. Our planner draws temporally correlated actions, then refines both the center of the search distribution and individual low-cost trajectories. Across six open-loop settings with DINO-WM and JEPA-WM, it succeeds in 489 of 576 episodes (84.9%) against 418 (72.6%) for optimized cross-entropy search, with a 6.16-fold geometric mean reduction in median planning time. Full-budget correlated search succeeds in 504 episodes but takes 6.14 times as long. A fixed five-round switch recovers most of the hybrid's performance and is faster on average. Replaying alternative decisions from identical Push-T populations reveals why the choice of reference matters. On 21 development scenes, the elite mean succeeds 13 times, the best sample 16 times, and refinement 17 times before the neighborhood check. These results support short, structured search with multiple refinement starts while limiting the evidence for adaptive switching or robust selection individually.

## 1. Introduction

A robot pushing an object toward a target must decide both how to approach the object and how to make contact. An action sequence that approaches from the wrong side may require a different route. Once a useful approach has been found, a small change in contact timing may suffice. A planner that draws the same number of trajectories at every iteration spends the same prediction budget on these two problems. **When is another population of trajectories worth its cost?**

Latent world models make this question practical to study. Given a current observation and a sequence of actions, a model predicts the representation of a future observation. A planner can compare this prediction with a goal representation without decoding images or training a task-specific policy (Zhou et al., 2024; Terver et al., 2025). The cross-entropy method (CEM) searches for low-cost actions by repeatedly fitting a proposal distribution to the best candidates. In the open-loop protocols we study, one planning call evaluates 300 trajectories in each of 30 rounds. At six model steps per trajectory, this amounts to 54,000 predicted transitions. A GPU can process candidates together, but each new population depends on the preceding scores.

Consider Push-T with JEPA-WM. An optimized implementation of full-budget CEM takes 62.45 seconds per plan at the median and succeeds in 62 of 96 episodes. Changing only the temporal correlation of the proposals raises success to 74 episodes at a similar latency of 60.41 seconds. This comparison suggests that the proposal distribution matters even at a substantial search budget. It also leaves the main computational expense intact. Can the planner retain much of this improvement while evaluating fewer populations?

We approach this problem by deciding **within each planning call** when to transfer computation from sampling to differentiation. We begin with the colored-noise prior used in iCEM (Pinneri et al., 2021). We then monitor two properties of the search. First, does the low cost of a promising candidate extend to several alternatives and to the distribution mean? Second, has the distribution contracted while the best cost has barely improved? Either observation can trigger a switch to local refinement. The planner differentiates through the frozen predictor to update a small batch of action sequences. It can return to population search once if the refined solution makes little progress relative to the first population.

The resulting planner succeeds in 68 of 96 Push-T episodes with JEPA-WM at a median latency of 8.15 seconds. The choice of reference changes the interpretation. Relative to independent proposals, the planner gains six successes and reduces median latency by a factor of 7.66. Relative to full-budget correlated proposals, it gives up six successes for a 7.42-fold reduction in median latency. These comparisons motivate reporting both task outcomes and time per decision. They also explain why the strongest full-budget sampling baseline is important even when it is too slow for the intended use.

A second question concerns attribution. A faster planner may benefit from better initial samples, a smaller population, a different rule for returning an action, or the gradients themselves. Changing all four together can hide a simpler explanation. We therefore compare a five-round mean, a five-round hybrid, and a variable-length hybrid. We also replay different actions from the very same search, so that a change in outcome cannot be explained by a luckier initial population.

We make three contributions.

- We relate temporal sampling to the sensitivity of the terminal objective and test where a local sensitivity argument breaks down.
- We develop a planner that uses the observed cost distribution to switch from correlated sampling to parallel refinement, with one optional retry. We account separately for forward evaluations, differentiation, and measured latency.
- We evaluate the resulting trade-off with frozen DINO-WM and JEPA-WM checkpoints. We separate the effects of search duration and action selection through full evaluations and counterfactual simulator replays.

## 2. Related Work

**Planning in learned representation spaces.** DINO-WM learns to predict the evolution of pretrained visual features under actions and uses these predictions for goal-directed planning (Zhou et al., 2024). Terver et al. (2025) study which modeling and planning choices affect physical control with joint-embedding predictive world models. Their released checkpoints and evaluation protocols let us hold the learned dynamics fixed while changing how the planner queries them. This distinction matters because a lower terminal feature distance need not imply a successful interaction in the simulator. We use feature distance to optimize actions and environment success to assess the resulting decisions.

**Sample-efficient trajectory optimization.** CEM fits a sampling distribution to an elite subset of candidate solutions (de Boer et al., 2005). In model-based control, iCEM improves sample efficiency through temporally correlated noise, elite reuse, and a decreasing population size (Pinneri et al., 2021). We adopt its temporal prior and retain a fixed population size within each sampling phase. This choice allows us to compare the effect of correlated proposals at a fixed evaluation budget. The subsequent reduction in work comes from ending population search and changing the optimizer. We include iCEM as a separate baseline because a sampling-only planner can itself offer a competitive latency–success trade-off.

**Combining population search and gradients.** GradCEM interleaves CEM with gradient updates to combine exploration and local optimization (Bharadhwaj et al., 2020). CEM-GD initializes gradient descent with high-scoring trajectories and reduces the sampling budget after the first control step (Huang et al., 2021). CEM-GD is particularly close to our approach. Its distinction between initial planning and subsequent replanning addresses how computation changes across control steps. We study a complementary decision available even when the controller makes only one plan. After observing a population, should the planner draw another one before starting gradient optimization? We use the ranks of low-cost trajectories, the cost of the incoming mean, and the evolution of the proposal scale to make this decision.

**Differentiable planning with world models.** Psenka et al. (2026) optimize intermediate virtual states under soft dynamics constraints, enabling parallel optimization across time. We retain the model's sequential rollout and optimize only the control inputs. Our parallelism comes from evaluating multiple candidates during search and multiple action updates during refinement. This preserves the prediction horizon and the released model's transition computation, while making the number of trajectories evaluated per decision variable.

## 3. Method

### 3.1. Planning objective and computational budget

Let $o_0$ and $o_g$ denote the initial and goal observations. A frozen encoder maps them to $z_0$ and $z_g$. Let $U=(u_1,\ldots,u_T)$ denote a sequence of normalized control inputs with $u_t\in\mathbb R^d$. The model consumes $q$ consecutive controls per prediction step, so a horizon of $H$ model steps spans $T=qH$ physical steps. We write

$$
\hat z_H(U)=F_\theta^{(H)}(z_0,U)
$$

for the terminal representation produced by the action-conditioned rollout, including the context required by the checkpoint. In the open-loop tasks, $H=6$ and $q=5$. With visual and proprioceptive representations denoted by $v$ and $p$, respectively, we use the released terminal objective

$$
J(U)=\frac{\|\hat v_H(U)-v_g\|_2^2}{D_v}
+\alpha\frac{\|\hat p_H(U)-p_g\|_2^2}{D_p},
\qquad \alpha=0.1,
$$

where $D_v$ and $D_p$ count the scalar elements of each representation. The planner minimizes $J$ over actions. All encoder and predictor parameters remain fixed. We compute the goal representation once and detach the initial representation before action refinement.

The computational decision arises after each population has been scored. Another CEM round evaluates $N$ complete trajectories. A local update instead evaluates a much smaller batch and differentiates through the rollout. Since backward passes and small batches have different hardware costs, a reduction in evaluated trajectories does not determine the latency reduction. We measure both quantities.

### 3.2. Temporally correlated population search

Independent action perturbations can cancel over time. For a simple illustration, suppose a one-dimensional system obeys $x_T=x_0+\sum_t u_t$. With common marginal variance $\sigma^2$ and temporal correlation matrix $C$, the variance of the terminal displacement is $\sigma^2\mathbf 1^\top C\mathbf 1$. Positive temporal correlations can therefore increase the range of displacements explored without increasing the variance of individual controls. Contact dynamics can also require rapid changes in direction. We retain all temporal frequencies and bias their relative power.

Following Pinneri et al. (2021), we filter independent Gaussian perturbations along the physical control axis. For each candidate and action coordinate, draw $\xi\sim\mathcal N(0,I_T)$. Let $\mathcal F$ be the unitary discrete Fourier transform. Define

$$
w_k=\frac{1}{\max(1,\min(k,T-k))},\qquad
Z=\frac{1}{T}\sum_{k=0}^{T-1}w_k^2,
\qquad
\eta=\mathcal F^{-1}\!\left(\frac{w}{\sqrt Z}\odot\mathcal F\xi\right).
$$

The symmetric weights yield a real perturbation. The normalization gives each time coordinate unit marginal variance before scaling and clipping. The zero-frequency component receives the same weight as the lowest nonzero frequency. We apply this operation over all $qH$ controls, including adjacent controls that fall into different model steps.

At round $r$, the proposal has mean $\mu_{r-1}$ and coordinatewise scale $\sigma_{r-1}$. Starting from zero mean and unit scale, we construct the population

$$
U_r^{(1)}=\mu_{r-1},\qquad
U_r^{(i)}=\Pi\!\left(\mu_{r-1}+\sigma_{r-1}\odot\eta^{(i)}\right),
\quad i=2,\ldots,N,
$$

where $\Pi$ applies the task's action bounds when present. We rank trajectories by increasing $J$ and update $\mu_r$ and $\sigma_r$ with the coordinatewise mean and sample standard deviation of the best $K$ trajectories. The spectral weights stay fixed. Including the incoming mean in the population gives its cost at no additional rollout expense.

**Which directions benefit?** Flatten the action sequence and let $D$ be the diagonal matrix of proposal scales. Write $C$ for the temporal covariance, replicated independently across action coordinates. At an interior point with gradient $g=\nabla J(\mu)$, the linearized change in cost is Gaussian with variance

$$
s_C^2=g^\top D C D g
=\sum_{j=1}^d\sum_{k=0}^{T-1}\frac{w_k^2}{Z}
  \left|[\mathcal F(Dg)_j]_k\right|^2.
$$

The second equality follows by diagonalizing the circulant covariance. Among $N-1$ independent perturbations and the mean, the expected improvement in the linear model is $s_C\mathbb E[\max(0,X_1,\ldots,X_{N-1})]$ for independent standard normal $X_i$. The factor multiplying $s_C$ is common to both samplers. Correlation helps precisely when the scaled gradient puts enough energy in frequencies with above-average power. A rapidly alternating gradient can favor white noise.

For the integrator above, the all-ones vector is the zero-frequency eigenvector. At $T=30$, the correlated proposal multiplies endpoint variance by $1/Z=7.22$ and standard deviation by 2.69. This gives a concrete mechanism for reaching distant goals. The argument concerns the proposal before clipping. Neither contact dynamics nor success thresholds satisfy the linear model globally. Section 5 tests this distinction.

### 3.3. Adaptive handoff and action refinement

**Deciding when to switch.** Let $c_{r,(j)}$ be the $j$-th smallest cost in round $r$, and let $b_r=\min_{s\le r}c_{s,(1)}$. We use the first population's best cost $b_1$ as a reference for the current planning problem. A single low-cost sample can be isolated, and averaging low-cost trajectories can produce a poor plan when they follow different routes. We therefore test both the quality of several candidates and the cost of the current proposal center. Starting at round two, a fresh search with $b_1>0$ can switch when

$$
\max\{c_{r,(3)},J(\mu_{r-1})\}\le 0.45 b_1.
\tag{1}
$$

Equation (1) uses the **incoming** mean, whose score is already available. Refinement starts from the **updated** mean and selected candidates. The test does not establish that the candidates belong to the same local minimum.

A second condition handles searches that have contracted without meeting the relative cost threshold. Starting at round five, we switch if

$$
\frac{1}{Td}\sum_{t,j}\sigma_{r,tj}\le 0.55
\quad\text{and}\quad
\frac{b_{r-1}-b_r}{\max(|b_{r-1}|,10^{-8})}\le 0.12.
\tag{2}
$$

We switch at the first satisfied condition and cap the initial search at 14 rounds. The thresholds are empirical. In particular, an unusually good first population makes Eq. (1) harder to satisfy, and a single round of slow progress can occur before convergence. The refinement and retry steps address these failure modes only approximately.

**Why retain individual actions?** Write the elites as $e_i=\mu_R+d_i$ with $\sum_i d_i=0$. For a locally twice differentiable objective and a sufficiently concentrated elite set, Taylor expansion gives

$$
\frac{1}{K}\sum_i J(e_i)-J(\mu_R)
=\frac12\operatorname{tr}\!\left(\nabla^2J(\mu_R)S\right)
+o\!\left(\max_i\|d_i\|^2\right),\quad
S=K^{-1}\sum_i d_i d_i^\top.
$$

Averaging cancels first-order deviations and can improve on the average elite in a convex neighborhood. It offers no ordering against the best elite. Negative curvature in directions of disagreement can even make the mean worse than the average. In a pushing task, two feasible approaches can average into a path that misses contact. These observations motivate keeping both types of start.

**Parallel refinement.** At the handoff round $R$, let $e_1,e_2,e_3$ be the three lowest-cost sequences in the last population. We run eight Adam trajectories in parallel (Kingma & Ba, 2015). Both $\mu_R$ and $e_1$ are optimized at three initial learning rates, $0.020$, $0.045$, and $0.075$. We also optimize $e_2$ at $0.045$ and $e_3$ at $0.075$. This gives four seed sequences and eight optimization paths. The mean exploits agreement among candidates, while the individual sequences preserve alternatives that averaging may remove.

Each path takes ten updates using $\nabla_U J(U)$, with Adam coefficients $(0.9,0.99)$, numerical stabilizer $10^{-8}$, and a per-trajectory gradient norm limit of 5. We anneal each learning rate to one tenth of its initial value with a cosine schedule and apply the action bounds after each update. We score the initial sequences and all ten updated iterates. Let $U^*$ denote the lowest-cost iterate across all paths and $U^\mu$ the lowest-cost iterate among paths initialized at $\mu_R$.

**Selection and retry.** We check whether the predicted cost at $U^*$ is sensitive to small action perturbations. We evaluate eight independent neighbors $\Pi(U^*+\delta_j)$, where $\delta_j\sim\mathcal N(0,0.04^2I)$. If their average cost exceeds $J(U^\mu)$, we return to $U^\mu$. Otherwise we keep $U^*$. This asymmetric comparison is a heuristic for selecting between two solutions. It cannot detect all errors in the learned dynamics.

Let $\tilde U$ denote the selected sequence. For a fresh open-loop search with $b_1>0$, we allow one retry if $J(\tilde U)/\max(b_1,10^{-6})>0.45$. The retry draws a fresh population from the initial distribution, runs five CEM rounds, and repeats refinement and selection. We retain the lower-cost result of the two attempts. This limits the extra computation assigned to difficult instances.

### 3.4. Computational accounting

A refinement pass scores $8(10+1)=88$ sequences and eight neighbors. If $I$ indicates a retry, the number of forward trajectory evaluations is

$$
Q=NR+96+I(5N+96).
$$

Each attempt also requires ten batched backward passes. For example, switching after five rounds with $N=300$ and no retry yields 1,596 scored sequences, compared with 9,000 for full-budget CEM. We keep the horizon fixed throughout. The count omits the cost of backpropagation, encoding, and optimizer operations, all of which enter our planning latency measurement when performed within the planning call.

## 4. Experiments

### 4.1. Protocol

**Open-loop evaluation.** We execute all six planned action blocks on Push-T, PointMaze, and Wall. Full-budget CEM and its correlated-proposal counterpart use $N=300$, $K=10$, and 30 rounds. The hybrid uses $(N,K)=(300,10)$ for DINO-WM and $(150,5)$ for JEPA-WM. The elite fraction is the same. The JEPA-WM comparison therefore includes a reduction in population size in addition to the change in optimization strategy. We interpret the measured speedups as properties of the complete planner.

**Feedback-based evaluation.** We report MetaWorld Reach and Reach-Wall separately. These tasks use seven planning calls per episode and a 15-round full-budget reference. The hybrid uses $(150,5)$ for both models and disables retries. Our main comparison uses the planner output directly. In a separate feedback ablation near the target, the controller adjusts the planned Cartesian commands using the observed hand position and goal coordinates. Let $e$ denote the current goal displacement, $d_0$ the initial distance, and $g=\min(1,2\|e\|_2/d_0)$ for $d_0>0$. When $g<1$, the controller replaces the physical translation command $u$ by $g\,\mathrm{clip}(u,-1,1)+(1-g)2e/d_0$. It leaves the gripper command unchanged. Only the Hybrid + feedback row includes this correction.

**Timing.** We use one RTX 3090 per run, FP32 computation, and disabled TF32. The optimized CEM controls and the hybrid use the same accelerated predictor implementation and retain only the terminal prediction required for scoring. We warm up the predictor before measurement and synchronize CUDA before and after each planning call. The timed interval includes encoding the current observation, search, any refinement and retry, and action transfer to the host. Goal encoding and simulator execution lie outside the interval. We report median and 95th-percentile latency per planning call and success per episode. We compute speedup as the ratio of the reference median to the method median.

**Comparison design.** Push-T requires moving a pusher and a T-shaped block to a goal configuration. PointMaze and Wall require reaching a target under spatial constraints. We use dataset start and goal pairs on Push-T and the released random-state protocols on PointMaze and Wall. Each task and checkpoint combination contributes 96 episodes. A success is the simulator's binary decision after execution. For each comparison, we take the geometric mean of the six ratios of within-setting medians. Pooling planning calls would give a different estimand. All results describe these evaluation runs. Episodes can share source trajectories, and some configurations were selected using Push-T. We do not assume 576 independent tests of generalization.

**Controls.** CEM-Opt uses a compiled predictor, omits intermediate outputs unnecessary for the objective, and removes diagnostic rollouts. Spectral changes the temporal proposal at the same budget. Short returns the elite mean after five correlated rounds. Fixed adds refinement, neighborhood selection, and the conditional retry at this same initial round count. Hybrid uses the switch in Section 3.3. We also compare a reduced-budget iCEM, the repository’s top-ten variant of MPPI (Williams et al., 2017), and a port of the GradCEM authors' optimizer. Appendix A details their distinct budgets. These comparisons measure attainable performance at particular operating points. Only the CEM-Opt versus Spectral contrast isolates the prior at full budget.

### 4.2. Open-loop success and latency

**Table 1. Open-loop outcomes.** Each cell reports successes out of 96 and median seconds per plan. D and J denote DINO-WM and JEPA-WM. The last column divides each method's median by Hybrid's within a setting, then takes the geometric mean. Values above one favor Hybrid in time.

| Planner | Push-T D | Push-T J | Maze D | Maze J | Wall D | Wall J | Success | Time ratio |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| CEM-Opt | 63 · 86.82 | 62 · 62.45 | 77 · 85.89 | 83 · 60.43 | 61 · 85.74 | 72 · 60.81 | 72.57% | 6.16× |
| Spectral | 75 · 86.52 | 74 · 60.41 | 95 · 86.48 | 95 · 61.57 | 81 · 86.06 | 84 · 60.41 | 87.50% | 6.14× |
| iCEM | 64 · 16.45 | 70 · 14.46 | 88 · 12.67 | 90 · 14.45 | 83 · 15.92 | 85 · 14.53 | 83.33% | 1.25× |
| MPPI | 76 · 86.84 | 75 · 62.47 | 67 · 86.09 | 76 · 60.49 | 45 · 87.91 | 56 · 60.36 | 68.58% | 6.18× |
| GradCEM | 8 · 25.68 | 7 · 19.08 | 71 · 25.60 | 62 · 18.97 | 10 · 25.69 | 26 · 20.50 | 31.94% | 1.90× |
| Short | 52 · 14.71 | 47 · 5.04 | 93 · 14.29 | 87 · 5.00 | 55 · 14.36 | 63 · 5.05 | 68.92% | 0.72× |
| Fixed | 71 · 16.85 | 66 · 7.12 | 93 · 16.76 | 88 · 6.74 | 87 · 16.65 | 78 · 7.10 | 83.85% | 0.92× |
| Hybrid | 72 · 19.62 | 68 · 8.15 | 91 · 25.31 | 91 · 6.74 | 83 · 17.16 | 84 · 5.74 | 84.90% | 1.00× |

![Planning time and success by model](figures/planning-frontier.png)

*Figure 1. Each point summarizes three tasks for one checkpoint family. Higher and farther left is preferable. The horizontal axis is logarithmic. The reversal between Fixed and Hybrid across panels is obscured by pooling the two models.*

**Where does the gain come from?** Changing the temporal covariance alone adds 86 successes to CEM-Opt, including at least 12 in every setting. Its runtime barely changes. Cutting correlated search to five rounds with the model-specific widths loses 107 successes relative to Spectral. Adding the refinement and retry procedure at five rounds recovers 86 of these in aggregate. The two differences of 86 have distinct references. The first concerns proposal quality at high budget. The second concerns what to do after a short search.

The second effect depends strongly on the task. Fixed adds 38 successes over Short across the two Push-T settings and 47 on Wall, compared with one on PointMaze. On PointMaze with DINO-WM, the mean alone succeeds in 93 episodes. Hybrid spends 11.02 additional seconds at the median and finishes two episodes behind. Refining every problem has a measurable opportunity cost.

**Does adaptive switching help?** Hybrid adds six successes over Fixed across 576 episodes while increasing the geometric mean of median times by 9.0%. On DINO-WM, Fixed matches the aggregate success of Spectral (251/288) in 16.75 versus 86.35 seconds by geometric mean. Hybrid attains 246/288 in 20.43 seconds. On JEPA-WM, Hybrid improves on Fixed from 232 to 243 successes and reduces the geometric mean from 6.98 to 6.81 seconds. The clearest favorable setting is Wall with JEPA-WM, where Hybrid gains six successes and saves 1.36 seconds. The main efficiency result survives a fixed handoff. The evidence for adjusting this handoff is conditional on the checkpoint and task.

**How strong are alternative optimizers?** Compared with iCEM, Hybrid gains nine successes overall. It is slower in all three DINO-WM settings and faster in all three JEPA-WM settings. On JEPA-WM the aggregate success counts actually favor iCEM by two. MPPI has the highest Push-T success in both columns despite weak results on Wall. The GradCEM port performs poorly on Push-T with its published code configuration. The comparison leaves open whether retuning its optimizer or selecting candidates after rescoring would close the gap.

### 4.3. Where the time goes

**Table 2. Hybrid computation per setting.** The first two columns describe the initial search before retry. Early and retry count episodes out of 96. Mean $Q$ includes retries. Latencies are median seconds conditional on retry status and the unconditional 95th percentile. Memory is the largest per-call peak allocation reported by PyTorch, in GiB.

| Setting | Mean rounds | Early (<5) | Retry | Mean $Q$ | No retry | Retry | P95 | Peak |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Push-T D | 5.31 | 10 | 27 | 2,139 | 16.81 | 33.61 | 33.69 | 8.62 |
| Push-T J | 5.21 | 9 | 37 | 1,203 | 7.09 | 14.16 | 14.22 | 2.62 |
| Maze D | 5.92 | 5 | 42 | 2,569 | 16.76 | 36.23 | 39.95 | 8.62 |
| Maze J | 5.12 | 8 | 24 | 1,076 | 6.73 | 13.44 | 13.47 | 2.62 |
| Wall D | 5.25 | 24 | 3 | 1,721 | 17.16 | 34.49 | 32.28 | 8.60 |
| Wall J | 4.38 | 54 | 3 | 779 | 5.74 | 14.50 | 10.00 | 2.62 |

The counter identity in Section 3.4 holds for all 576 Hybrid calls. Only 110 switch before round five, 54 of them on Wall with JEPA-WM. Another 136 calls use a second attempt. A retry is associated with roughly twice the conditional median latency on Push-T. This comparison is descriptive because retry decisions depend on the instance. On Wall with DINO-WM only three calls retry, yet the 95th percentile is 32.28 seconds. Variation in the duration of the initial search also matters. A system with a strict deadline should budget for both sources of variation.

## 5. What changes the selected action?

### 5.1. Holding the search fixed

A comparison of two complete planners confounds the candidate set with the rule used to select a trajectory. We instrument one five-round search per scene on Push-T with DINO-WM. We use 21 development scenes from distinct source trajectories, one planning seed per scene, 300 candidates, and ten elites. We disable retry so every comparison shares the same sampled actions. In each scene we reset the simulator to the same state four times and execute all 30 physical controls of each alternative. Instrumented runs contribute no timing measurements to Section 4.

**Table 3. Counterfactual decisions from the same search.** Changes count paired success flips relative to the preceding row. The refined action minimizes the predicted objective over all starts and iterates. The checked action is the planner’s returned sequence without retry. Its cost is reconstructed from the winning path or, when the check changes the action, the best mean-start path.

| Decision | Median predicted cost | Success | Gained | Lost |
|---|---:|---:|---:|---:|
| Mean of final elites | 0.1441 | 13/21 | — | — |
| Best final sample | 0.1336 | 16/21 | 4 | 1 |
| Best refined iterate | 0.0797 | 17/21 | 1 | 0 |
| After neighborhood check | 0.0797 | 16/21 | 0 | 1 |

The mean has higher model cost than the best sample in 14 scenes. The best refined iterate comes from a mean-initialized path in six scenes and from an individual elite in fifteen. Five of the eight paths start from individual elites, so these counts also reflect how we allocated starts. Relative to the mean, the checked action gains four successes and loses one. Resampling the 21 paired scene differences 10,000 times gives a descriptive 95% percentile interval of −4.8 to +33.3 percentage points for this difference. This small study establishes that selection can change the outcome. It cannot reliably order the four policies by expected success.

![Simulator paths for two opposing outcomes](figures/push-decisions.png)

*Figure 2. The first scene in manifest order for each direction of disagreement between mean and best sample. Blue traces the pusher and orange the block center in simulator coordinates. Open circles mark starts, dots every fifth control, squares endpoints, and crosses goals. Axes share limits within each row. Block orientation also enters success.*

Push-T requires joint position error below 20 and wrapped block orientation error below 20 degrees. In scene 1, the mean follows a shallower arc and misses the position threshold at 22.87. The best sample reaches 17.21 and the checked action reaches 7.50. In scene 9, the model assigns the best sample a lower cost than the mean (0.089 versus 0.112), yet the block moves away from its target. Position error rises from 12.32 to 26.74. Refinement restores success at 13.30. These opposing errors motivate keeping both starting points.

![Optimization of latent cost versus simulator position error](figures/refinement-cost.png)

*Figure 3. Left, the best objective so far across eight paths, normalized by each scene's best starting value. Right, each line connects four alternative executions from the same initial state. The dashed line is the position threshold. Red highlights scene 13, the one outcome reversed by neighborhood selection.*

### 5.2. What does a lower model cost guarantee?

Writing $J=\|W^{1/2}(F(U)-z_g)\|^2$ for the weighted terminal residual, the action gradient is $2\,D F(U)^\top W(F(U)-z_g)$. Backpropagation computes this vector without forming the full terminal Jacobian. When the predictor is accurate in a neighborhood, the gradient gives a direction that reduces the modeled residual. It can also amplify local modeling error. If a differentiable physical surrogate $L$ satisfies $\|\nabla L-\nabla J\|\le \epsilon$, then

$$
D_{-\nabla J} L \le -\|\nabla J\|(\|\nabla J\|-\epsilon).
$$

This follows by adding and subtracting $\nabla J$ and applying Cauchy–Schwarz. The bound applies to an infinitesimal negative-gradient direction. We have no measured bound on $\epsilon$, and Adam, contact discontinuities, and discrete success further limit the argument. The empirical test is therefore to execute the resulting controls.

Across scenes, the median relative decrease from the better of the mean and best sampled action to the best refined iterate is 29.6%. The best-so-far curve decreases by construction. From update seven through ten its median is unchanged, although some individual paths can still improve. The gain in simulator successes over the best sample is just one. A five-round best-sample policy deserves a full-budget evaluation before attributing the entire Fixed versus Short gap to differentiation.

The neighborhood test addresses another failure mode. For small isotropic noise of scale $\tau$ at an interior point, the expected perturbed cost is approximately $J(U)+\tau^2\operatorname{tr}(\nabla^2 J(U))/2$. The check thus reacts to sharp minima, subject to sampling error from only eight draws. It changes five returned sequences. In scene 13, position error increases from 17.13 to 20.53, turning success into failure. The check measures curvature of the learned objective, and its comparison to an unperturbed alternative is asymmetric. We find no independent evidence of improved robustness.

### 5.3. Can a scene-specific spectrum do better?

The linear prediction in Section 3.2 suggests increasing power where the cost gradient has high energy. In a separate CPU FP32 diagnostic, we mix equal parts of the fixed spectrum and the normalized zero-action gradient power. Each scene has 15 shared random innovations and a zero action. A control borrows the preceding scene's mixed spectrum cyclically. The zero-frequency component accounts for 90.0% of gradient energy on average. The mixture increases its share of proposal power from 24.1% to 57.0%.

The local model predicts a 1.501-fold increase in cost standard deviation, almost identical to the mismatched control's 1.496. Mean best cost actually rises from 0.5935 to 0.6127, compared with 0.6138 for the mismatched control. All three fail on all 21 single-round replays. The signal primarily identifies sensitivity to sustained displacement. Power discards sign and phase, both important for specifying when and where to push.

We also test an update based on elite innovation energy in a separate paired 96-episode Push-T evaluation with DINO-WM. The fixed spectrum succeeds 72 times at 19.46 seconds median. Updating the spectrum gains one success and loses five, reaching 68 at 19.48 seconds. We retain the fixed prior. These runs use a separate manifest and are excluded from Table 1.

## 6. Discussion and limitations

The strongest finding is that a short correlated search can be a useful starting point for refinement. The evidence for a particular stopping rule is weaker. A five-round switch is a competitive default for DINO-WM. The adaptive rule is most promising when the incoming mean and several alternatives become useful unusually early, as suggested by Wall with JEPA-WM. The observed association does not identify the optimal switch for an individual scene.

The comparison has three important limitations. First, population size, local optimization, and retry contribute different costs. A matched-time sweep with a best-sample control and an independently disabled retry would narrow the attribution. Second, thresholds and budgets were developed with access to these tasks. There is one main run per setting, with shared source trajectories and no independent multi-seed replication of the entire table. Small differences should be treated as descriptive. Third, changing predictors, action packing, hardware, or the controller can change the balance of sampling and differentiation. The feedback experiment in Appendix B illustrates how extra state information can change a comparison.

## 7. Conclusion

For frozen DINO-WM and JEPA-WM, temporal correlation improves search at full budget. Much of that performance can be recovered at lower latency by ending population search early and refining a small set of distinct actions. The strongest full-budget correlated reference still wins 15 more episodes than Hybrid. The choice of which sampled action to return explains a substantial part of the difference in our small replay study. Future evaluations should measure this choice directly alongside search budget and latency.

## Impact statement

Reducing planning time could lower the cost of evaluating learned controllers and enable more frequent replanning. The measured delays remain several seconds even in simulation. Model-based optimization can select actions that exploit prediction errors, and retries make execution time variable. Physical deployment would require independent safety checks, time limits, and validation under disturbances. The experiments establish no safety guarantee.

## References

Bharadhwaj, H., Xie, K., and Shkurti, F. [Model-Predictive Control via Cross-Entropy and Gradient-Based Optimization](https://arxiv.org/abs/2004.08763). 2020.

de Boer, P.-T., Kroese, D. P., Mannor, S., and Rubinstein, R. Y. [A Tutorial on the Cross-Entropy Method](https://doi.org/10.1007/s10479-005-5724-z). *Annals of Operations Research*, 134, 19–67, 2005.

Huang, K., Lale, S., Rosolia, U., Shi, Y., and Anandkumar, A. [CEM-GD: Cross-Entropy Method with Gradient Descent Planner for Model-Based Reinforcement Learning](https://arxiv.org/abs/2112.07746). 2021.

Kingma, D. P. and Ba, J. [Adam: A Method for Stochastic Optimization](https://arxiv.org/abs/1412.6980). *International Conference on Learning Representations*, 2015.

Pinneri, C., Sawant, S., Blaes, S., Achterhold, J., Stueckler, J., Rolinek, M., and Martius, G. [Sample-efficient Cross-Entropy Method for Real-time Planning](https://proceedings.mlr.press/v155/pinneri21a.html). *Proceedings of the 2020 Conference on Robot Learning*, PMLR 155, 2021.

Psenka, M., Rabbat, M., Krishnapriyan, A. S., LeCun, Y., and Bar, A. [Parallel Stochastic Gradient-Based Planning for World Models](https://proceedings.mlr.press/v306/psenka26a.html). *International Conference on Machine Learning*, 2026.

Terver, B., Yang, T.-Y., Ponce, J., Bardes, A., and LeCun, Y. [What Drives Success in Physical Planning with Joint-Embedding Predictive World Models?](https://arxiv.org/abs/2512.24497). 2025.

Williams, G., Wagener, N., Goldfain, B., Drews, P., Rehg, J. M., Boots, B., and Theodorou, E. A. Information Theoretic MPC for Model-Based Reinforcement Learning. *IEEE International Conference on Robotics and Automation*, 2017.

Zhou, G., Pan, H., LeCun, Y., and Pinto, L. [DINO-WM: World Models on Pre-trained Visual Features enable Zero-shot Planning](https://arxiv.org/abs/2411.04983). 2024.

## Appendix A. Implementation and additional results

### A.1. Planner procedure

1. Encode the goal and initial observation with the released checkpoint. Initialize the proposal in normalized action space.
2. Draw a correlated population, substitute the incoming mean in slot zero, and score terminal predictions. Record the first minimum, running minimum, and current third order statistic.
3. Fit the next proposal to the elites. For Hybrid, exit when Eq. (1) or (2) applies or the round cap is reached. For Fixed, exit after five rounds.
4. Form eight paths from the updated mean and three last-round elites. Keep an incumbent for all paths and another for mean starts. Update the actions with Adam, including the final iterate in the comparison.
5. Evaluate eight neighbors and apply the selection rule. If the selected cost exceeds the retry threshold, repeat steps 2–5 once from a fresh initial proposal with five search rounds. Return the lower-cost selected sequence.

With the 14-round cap and one retry, the open-loop upper bound is $19N+192$ scored trajectories and 20 batched backward passes. This gives 5,892 trajectories for DINO-WM and 3,042 for JEPA-WM. A latency model for one attempt is $R\,t_f(N)+11t_f(8)+10t_b(8)+t_f(8)+t_{\rm overhead}$, where $t_f$ and $t_b$ are forward and incremental backward costs at a given batch size. Replacing further population rounds is beneficial only when their saved time exceeds refinement, selection, and any retry. Small batches can leave GPU capacity unused. The analysis explains why counting candidates alone can misorder implementations.

### A.2. Baseline details

- **CEM-Opt and Spectral.** Both reserve a mean candidate and use the same terminal predictor path. The latter filters samples along the physical time dimension. Push-T uses relative controls. Tasks with bounded controls apply the corresponding limits in normalized coordinates.
- **iCEM.** We use the reduced configuration with 240 initial proposals, integer division by 1.35 after each round, a floor of 20, and 16 rounds. The open-loop counts are 240, 177, 131, 97, 71, 52, 38, 28, and eight rounds of 20, totaling 994 new scores. Ten elites determine the update, with 10% weight on the previous moments. Three elites can carry scores across rounds within a call. The final selection uses the best evaluated sequence. This implementation has a separate execution path, so speed differences include software effects. A larger iCEM setting with 1,742 scores achieves 78/96 on Push-T D at 29.02 seconds versus 64/96 at 16.45 seconds in Table 1.
- **MPPI.** The local variant retains the ten lowest costs and samples from weighted final elites. Weights are proportional to $\exp[-0.5(J-J_{\min})]$. Initial scale is 2.0 and evaluation adds no final exploration noise. It uses the full reference population and round count with its own action handling. This is a specific implementation of weighted sampling.
- **GradCEM.** We follow the [released optimizer](https://github.com/homangab/gradcem/blob/02a8b36269704ab7e4c1207b6420cc788286fd67/mpc/gradcem.py) with 100 candidates, 20 elites, ten rounds, and RMSprop at 0.1. It ranks by pre-update score and selects updated actions using those ranks. Microbatches of ten yield 100 backward calls per plan. This differs from rescoring the updated population. The configuration was transferred without a task-specific learning-rate sweep.

**Table A1. Open-loop P95 seconds per plan.** Percentiles use linear interpolation at index $0.95(n-1)$ on sorted, zero-indexed times. See Table 1 for medians.

| Method | Push-T D | Push-T J | Maze D | Maze J | Wall D | Wall J |
|---|---:|---:|---:|---:|---:|---:|
| CEM-Opt | 87.11 | 62.53 | 86.11 | 60.59 | 86.08 | 60.88 |
| Spectral | 86.67 | 60.58 | 86.82 | 61.74 | 86.32 | 60.51 |
| iCEM | 16.49 | 14.48 | 12.71 | 14.47 | 15.97 | 14.62 |
| MPPI | 87.14 | 62.56 | 86.65 | 60.63 | 88.31 | 60.58 |
| GradCEM | 25.81 | 19.26 | 25.66 | 19.04 | 25.80 | 20.57 |
| Short | 14.74 | 5.06 | 14.34 | 5.02 | 14.41 | 5.06 |
| Fixed | 33.72 | 14.28 | 33.51 | 13.48 | 16.74 | 7.17 |
| Hybrid | 33.69 | 14.22 | 39.95 | 13.47 | 32.28 | 10.00 |

## Appendix B. Feedback-based control

**Table B1. MetaWorld.** Each cell reports successes out of 48 and per-call P50/P95 in seconds over 336 planning calls. Hybrid + feedback uses the extra Cartesian correction in Section 4.1.

| Method | Reach D | Reach J | Reach-Wall D | Reach-Wall J |
|---|---:|---:|---:|---:|
| CEM-Opt | 16 · 44.76/44.91 | 19 · 30.30/30.44 | 19 · 43.54/43.89 | 6 · 30.20/30.46 |
| Spectral | 21 · 43.49/43.71 | 7 · 30.30/30.42 | 18 · 43.84/44.09 | 11 · 30.25/30.53 |
| iCEM | 19 · 12.31/12.36 | 20 · 14.55/14.60 | 13 · 12.20/12.31 | 12 · 14.49/14.53 |
| MPPI | 20 · 43.55/43.87 | 24 · 30.30/30.65 | 13 · 43.95/44.24 | 11 · 31.18/31.27 |
| GradCEM | 20 · 27.61/27.97 | 19 · 19.07/19.18 | 15 · 25.85/25.96 | 12 · 18.92/19.10 |
| Hybrid | 12 · 9.69/9.84 | 22 · 6.84/6.86 | 17 · 9.68/11.12 | 6 · 6.70/7.69 |
| Hybrid + feedback | 43 · 9.69/9.75 | 41 · 6.70/6.74 | 40 · 9.96/10.04 | 31 · 6.72/7.72 |

Without hand guidance, Hybrid succeeds in 57/192 episodes (29.69%) versus 60/192 (31.25%) for CEM-Opt, with a 4.51-fold geometric mean speedup in median planning time. This three-episode difference does not establish equivalence. Adding the Cartesian correction raises success to 155/192 (80.73%), a gain of 98 episodes at similar latency. The large success gain therefore depends on the extra control signal. We exclude both MetaWorld variants from open-loop aggregates.

## Appendix C. Reproducibility

The [evaluation notes](../research/optcem/README.md) describe numerical checks, compilation, and the two five-round controls. The [planner](../experiments/hybrid_planner.py) consumes the [300-candidate](../experiments/configs/spectral300.json) and [150-candidate](../experiments/configs/spectral150.json) configurations with FP32 overrides. The [spectrum diagnostic](../research/adaptive_spectrum/README.md) defines the zero-action gradient probe. In the [paired feedback test](../research/adaptive_spectrum/full96.py), elite innovation power relative to population power is clipped to [0.5, 2], multiplied by the fixed prior, renormalized, and mixed equally with the previous spectrum.

The [replay instrument](../research/paper/trace.py) records all eleven refinement evaluations, verifies the first two seeds against the last population, and replays four choices per scene. The [analysis](../research/paper/selection.py) uses a fixed bootstrap seed of 2026. The [audit](../research/paper/audit.py) reads completed episode records and checks the trajectory counts. Raw logs and model weights are external to the manuscript. Exact commands and dependencies are in the [artifact instructions](../research/paper/README.md).

## Appendix D. Additional baselines

**Table D1. Additional baselines.** Each cell gives successes over episodes and per-call P50/P95 in seconds. Original CEM success comes from the historical full evaluation. We measured its latency separately over the first four episodes per setting with the full search budget and the synchronized timer in Section 4.1. This yields four calls per open-loop setting and 28 per feedback setting. The small samples make P95 descriptive only. Historical episode means remain in the [supplement](BASELINE_SUPPLEMENT.md). D and J denote DINO-WM and JEPA-WM.

| Setting | Original CEM | COSTGRAD | DemoProp-Restrict |
|---|---:|---:|---:|
| Push-T D | 62/96 · 149.98/150.15 | 0/96 · 57.91/58.14 | 68/96 · 1.66/1.68 |
| Push-T J | 62/96 · 131.49/132.25 | 55/96 · 54.35/54.47 | 70/96 · 1.45/1.46 |
| PointMaze D | 77/96 · 115.11/115.32 | 78/96 · 47.62/47.81 | 63/96 · 1.26/1.28 |
| PointMaze J | 83/96 · 131.23/131.40 | 73/96 · 53.96/54.12 | 62/96 · 1.44/1.45 |
| Wall D | 61/96 · 143.56/143.64 | 37/96 · 56.15/56.35 | 62/96 · 1.58/1.58 |
| Wall J | 72/96 · 131.53/131.56 | 46/96 · 54.18/54.30 | 67/96 · 1.45/1.46 |
| Reach D | 17/48 · 55.73/55.90 | 27/48 · 22.71/22.94 | 20/48 · 1.23/1.23 |
| Reach J | 19/48 · 65.74/66.21 | 14/48 · 27.06/27.20 | 21/48 · 1.48/1.51 |
| Reach-Wall D | 19/48 · 55.23/55.79 | 17/48 · 22.94/23.05 | 18/48 · 1.20/1.20 |
| Reach-Wall J | 6/48 · 65.61/65.82 | 0/48 · 27.21/27.33 | 15/48 · 1.45/1.45 |

Original CEM uses the released planning budget. Push-T D uses an eight-rank episode manifest, so differences from the single-rank runs need not be paired. The local COSTGRAD reproduction retains 128 of 256 positions. Both zero-success runs completed their full schedules. Their cause remains unresolved, limiting conclusions about the original method.

DemoProp-Restrict retrieves 100 demonstration windows using proprioceptive keys, scores them with the frozen model and returns the best without further search. The timer includes retrieval and excludes index construction. This external source of actions changes the information available to the planner. We exclude these comparisons from the speed ratios in Table 1.

**Table D2. Additional optimizer runs.** Entries give successes over completed episodes and P50/P95 seconds per planning call. Only GRASP on Push-T D and PointMaze D reached 96 episodes. All other numeric entries are interrupted prefixes subject to stopping bias. A dash indicates no completed episodes. Neither method completed a feedback setting.

| Setting | GRASP | DemoProp-Warm |
|---|---:|---:|
| Push-T D | 19/96 · 36.69/37.40 | 9/13 · 149.91/150.07 |
| Push-T J | 14/53 · 101.66/107.17 | 11/15 · 131.56/132.08 |
| PointMaze D | 25/96 · 32.19/33.52 | 13/17 · 114.93/115.08 |
| PointMaze J | 13/53 · 101.75/106.58 | 12/15 · 130.89/130.99 |
| Wall D | 4/51 · 36.59/38.05 | — |
| Wall J | 2/21 · 104.06/110.47 | — |

The GRASP adaptation uses 500 joint updates of actions and virtual states plus 500 action synchronization updates per plan. Its terminal visual objective omits the proprioceptive penalty. DemoProp-Warm initializes search from demonstrations and is distinct from the retrieval-only variant in Table D1. We report interrupted runs for transparency and draw no full-suite comparison from them. See the [supplementary records](BASELINE_SUPPLEMENT.md) for episode means, call counts, and run identifiers.
