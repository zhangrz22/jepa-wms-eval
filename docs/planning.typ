#set document(title: "When Can a Frozen World Model Stop Searching?")
#set page(paper: "a4", margin: (x: 24mm, top: 21mm, bottom: 21mm),
  header: context if counter(page).get().first() > 1 {
    set text(size: 8pt, fill: rgb("#456275"))
    [FROZEN WORLD MODELS #h(1fr) PLANNING AND CONTROL  /  WORKING PAPER]
  }, footer: context {
    set text(size: 8.5pt, fill: rgb("#456275"))
    [Research draft  ·  13 December 2026 #h(1fr) #counter(page).display("1 / 1", both: true)]
  })
#set text(font: "Libertinus Serif", size: 11pt, lang: "en")
#set par(justify: true, leading: .57em)
#set heading(numbering: "1.1")
#let ink = rgb("#12334b")
#let teal = rgb("#086d69")
#let frost = rgb("#e6f3f0")
#show heading: it => block(above: 13pt, below: 7pt, text(fill: ink, it))
#let labelnote(body) = block(above: 3pt, below: 8pt, text(size: 9.5pt, fill: ink, body))
#let results(widths, ..cells) = {
  set text(size: 9.6pt)
  table(columns: widths, align: (col, row) => if col == 0 {left} else {right},
    fill: (_, y) => if y == 0 {ink} else if calc.odd(y) {rgb("#f2f6f7")},
    stroke: none, inset: (x: 5pt, y: 4.2pt),
    ..cells.pos().enumerate().map(((i, elem)) => if i < widths.len() {text(white, weight: "bold", elem)} else {elem}))
}
#text(size: 9pt, fill: teal, weight: "bold")[RESEARCH DRAFT   /   TEST-TIME PLANNING]
#v(6pt)
#text(size: 25pt, weight: "bold", fill: ink)[When Can a Frozen World Model #linebreak()Stop Searching?]
#v(3pt)
#text(size: 14pt, fill: teal)[Paired tests of search width, early handoff and selective retries]
#v(11pt)
#block(fill: frost, inset: 12pt, width: 100%)[
  *Abstract.* When should a frozen visual world model pay for a second search? We test this question with DINO-WM on Push-T. Searching at full width first, then trying a smaller set of correlated actions before a restart, reduced median planning time from 14.15 to 2.24 seconds. The median paired speedup was *6.41×* and cumulative planning time fell by *80.0%*. The policy solved 65 of 96 episodes, compared with 61 for full search. The 95% interval for the difference was [−2.53, 10.99] percentage points. Starting small produced larger speedups but less consistent evidence of success across two samples. The wide-first result is exploratory. We selected the policy after inspecting earlier trials and have tested it on only the original sample.
]
= How much speed survives a success constraint?
A world model predicts the consequences of candidate actions. On Push-T, our planner must choose how to move a T-shaped object to a target pose. The reference uses 30 rounds of the cross-entropy method (CEM), each evaluating 300 candidate plans. It uses BF16 and scaled dot-product attention. We ask when early exits preserve success after execution.

#v(6pt)
#image("figures/selection.svg", width: 100%, alt: "Median paired speedups and trajectory-bootstrap intervals for success differences")
#labelnote[*Figure 1. Choosing a planner on the original 96 episodes.* Each row uses full CEM in its own session (61 solved). Bars show median paired speedup. Dots and whiskers show the success difference and its 95% interval in percentage points (pp). We require at least 1.5× and a left endpoint strictly above −3 pp (dashed line). The interval for the fastest policy extends to −7.50 pp.]

= Relation to prior work
DINO-WM #link("https://arxiv.org/abs/2411.04983")[[1]] and JEPA-WMs #link("https://arxiv.org/abs/2512.24497")[[2]] turn a goal image into a planning objective. Bharadhwaj et al. #link("https://arxiv.org/abs/2004.08763")[[3]] interleave CEM and gradients. Huang et al. #link("https://arxiv.org/abs/2112.07746")[[4]] initialize local descent with sampled trajectories. Psenka et al. #link("https://proceedings.mlr.press/v306/psenka26a.html")[[5]] explore parallel stochastic gradient planning. We study when to switch from sampling to refinement and where to insert a second proposal.

Yin et al. #link("https://arxiv.org/abs/2611.41001")[[6]] study proposals held over each action block. We test this constraint at reduced width, then release it for refinement. Tian et al. #link("https://arxiv.org/abs/2611.27124")[[7]] show why a lower model cost can coincide with a worse executed plan. We therefore track which episodes change outcome after execution.

#pagebreak()
= When does a second search pay off?
The wide-first policy begins with 300 candidates per round. From round two, it may switch to local refinement if the third-best sample and the incoming mean both cost at most 45% of the first-round minimum. If the refined cost still exceeds that target, we try a smaller search with correlated actions. We restart at full width only if the cheaper of the two plans still misses the target.

#image("figures/paths.svg", width: 100%, alt: "Of 96 episodes, 67 stopped after the first search, nine after the proposal, and twenty ran a wide restart.")
#labelnote[*Figure 2. Three paths through the planner.* Rightward arrows count episodes continuing to another search. Each lower box gives the outcome and end-to-end planning time for the episodes that stopped at that stage. Nine episodes avoided a restart after the proposal. The proposal supplied the final plan in 17 cases, including eight that also ran the restart.]

== Where does the remaining time go?
The 20 episodes that reached the restart used 101.13 of 272.97 planning seconds (37.0%) and yielded two successes. The gate selects difficult cases. Measuring the effect of removing this restart would require replaying those same cases with the restart disabled.

#image("figures/paired.svg", width: 100%, alt: "All 96 vertical pairs show faster plans. Outcome reversals appear below the latency distribution.")
#labelnote[*Figure 3. Every pair was faster.* Each line joins a full CEM time (upper dot) to the corresponding wide-first time (lower dot). Marks below the axis identify ten new successes and six lost successes. The other 80 episodes comprise 55 successes and 25 failures shared by both methods.]

== Two different summaries of speed
For each episode we divide the time of full CEM by the wide-first time. The median of those ratios is *6.41×* (95% interval [5.24, 6.54]×). Summing each arm first gives *5.00×*, or 80.0% less planning time across the batch. The second measure weights each speed ratio by the corresponding wide-first duration. The total candidate count fell from 864,000 to 269,520. Peak allocated memory rose from 3.89 to 5.14 GB.

The 95% interval on success cleared the project margin by 0.47 pp and includes zero. Median position and angle errors both rose. In a separate comparison against the existing hybrid, the median paired speedup was 1.185× and the 95th percentile of planning time increased. The appendix reports both paired sessions.

#pagebreak()
= Planning under a fixed model
Each of $H=6$ predicted steps consumes five consecutive two-dimensional actions. The frozen predictor rolls the encoded initial observation forward. We score each candidate with the terminal objective
$ J(a) = "MSE"(hat(z)_H^v, z_g^v) + 0.1 "MSE"(hat(z)_H^p, z_g^p), $
where $v$ and $p$ denote visual and proprioceptive representations and $g$ denotes the goal. The 30-round reference samples 300 candidates, ranks all of them and refits a diagonal Gaussian to the top ten. The current mean occupies the first candidate slot. The controller executes all 30 primitive actions open loop on Push-T.

#image("figures/task.svg", width: 100%, alt: "Push-T schematic with black pusher, blue object and green goal. Six blocks of five actions are ranked by a frozen predictor.")
#labelnote[*Figure 4. What the planner scores.* The pusher (dark circle) moves the blue object toward the green target. Each column in a block is one action. The drawing illustrates the task geometry. All reported successes come from simulator execution.]

== The existing hybrid (v3.1)
The frozen rollout uses separate mask-free attention calls for the two causal frame blocks. The first step provides reusable keys and values for the next step. The final layer skips the historical frame's unused output. DINO-WM pads linear projections while normalizing the original channels. JEPA-WM pads each width-25 attention head to 32 and retains the original scale of 0.2. These algebraic changes permit floating-point discrepancies. The hybrid runs the predictor under FP16 autocast and evaluates the refinement loss in FP32.

The first phase runs 5–14 full-width rounds. After round five, it can hand off when the mean action standard deviation is at most 0.55 and the relative improvement in the running best is at most 0.12. The second phase runs ten batched Adam updates from eight starts derived from the mean and leading samples. The learning rates (0.020, 0.045 and 0.075) follow a cosine decay. The planner probes eight perturbations of the best action with standard deviation 0.04. If their average cost exceeds the best unperturbed cost from a mean-initialized start, it chooses that mean-derived action. When the remaining cost exceeds 45% of the first-round minimum, the planner can spend five more CEM rounds and another refinement, keeping the lower selected cost. These steps predate this study's new rule.

== The all-ten handoff control
Let $J_(t,(i))$ be the $i$-th smallest candidate cost in round $t$, and $b = J_(1,(1))$. An earlier variant uses all ten elites and omits the mean check. On cold starts, from round five, we also switch if
#block(fill: frost, inset: 7pt, width: 100%)[
  $ b > 0 quad "and" quad J_(t,(10)) <= 0.45 b. $
]
The threshold reuses the restart ratio. The tenth order statistic tests whether all ten current elites have made progress. A single exceptionally cheap sample cannot alone satisfy this condition. The rule does not imply that these samples are distinct, correspond to a physical contact, or lead to successful execution. It leaves the original handoff, maximum duration, refinement and restart mechanism in place. Earlier switching can change the random draws consumed by later stages.

== Controls for search width
We compare two 96-candidate variants to v3.1. Independent sampling retains 60 random coordinates per trajectory. Held sampling draws 12 coordinates and repeats each action five times within its block. Both retain ten elites. Reducing the population also changes the elite fraction from 3.3% to 10.4%. These controls measure the complete budget policies, including this change.

#pagebreak()
= Protocol and archival evidence
All reported timings cover a CUDA-synchronized call to the goal-conditioned agent after warm-up on an RTX 5090. Goal encoding, compilation, simulator replay and result serialization lie outside that boundary. Each ratio divides reference latency by candidate latency on the same episode and GPU. We report the median of those ratios. Shared load can change absolute times. We keep the original and new comparisons separate.

The primary Push-T criterion requires a final position error below 20 in the joint four-coordinate state and wrapped object angle error below 20 degrees. Each pair reuses an initial state, goal, environment seed and planning seed. We resample source trajectories 10,000 times with replacement, computing episode-weighted differences within each draw. We use the percentile 95% interval with random seed zero. The project requires a median speedup of at least 1.5× over the full reference and a lower bound strictly above −3 percentage points (pp).

#results((1fr, 63pt, 56pt, 65pt, 90pt),
  [Push-T, 96 episodes], [Solved / 96], [Lost / won], [Speedup], [95% CI (pp)],
  [DINO · 15 rounds], [61], [1 / 1], [2.00×], [−2.88, 2.94],
  [DINO · spread stop], [62], [1 / 2], [2.16×], [0.00, 3.13],
  [DINO · early shrink], [61], [6 / 6], [2.76×], [−5.98, 7.14],
  [DINO · FP8 and fixed switch], [53], [11 / 3], [9.09×], [−15.00, −2.08],
  [*DINO · v3.1*], [*64*], [*4 / 7*], [*4.81×*], [*−2.56, 8.82*],
  [JEPA · spread stop], [62], [5 / 6], [16.35×], [−4.44, 6.38],
  [JEPA · v3.1], [62], [8 / 9], [22.24×], [−6.41, 8.41],
)
#labelnote[*Table 1.* Archived trials against the corresponding 30-round BF16 + SDPA reference (61/96 for each model). Lost and won count discordant pairs. The two references use different predictors. JEPA's reference evaluates 150 candidates per chunk.]

The two 61/96 DINO rows illustrate why total successes alone are insufficient. Switching six wins in each direction leaves the point estimate unchanged but widens the interval enough to fail the project criterion. The DINO hybrid passes by just 0.44 pp at the lower endpoint. Its confidence interval includes zero, so it does not establish superiority in success. JEPA's larger speedup accompanies 17 reversals.

== What happens in closed loop?
#results((1fr, 82pt, 68pt, 68pt, 92pt),
  [MetaWorld], [Final success], [Any step], [Speedup], [95% CI (pp)],
  [DINO · reach], [19 → 20], [40 → 46], [3.60×], [−16.67, 20.83],
  [JEPA · reach-wall], [14 → 10], [21 → 19], [17.69×], [−25.00, 8.33],
)
#labelnote[*Table 2.* Archived 15-round reference → warm hybrid, 48 episodes per row. Each episode sums seven planning calls. The statistical unit is the episode.]

The closed-loop variant shifts the previous sequence by three actions at model resolution and disables restarts on warm replans. Neither interval excludes a three-point drop. In reach-wall, the mean terminal distance decreased from 0.726 to 0.687 despite four fewer successes. The comparison also changes model and task together, so it cannot identify an architecture effect.

#pagebreak()
= Fresh comparisons on the development episodes
We used PyTorch 2.7.0 with CUDA 12.8 on one RTX 5090 per run. Each comparison reused the fixed 21-episode development manifest, one episode per source trajectory. We cycled arm permutations within the device. We verified the new branch on one development episode before continuing. That episode counts once in the 21. The reference for the incremental comparisons is the fastest archived DINO configuration that passed the project criterion, v3.1. We also use the same named configuration for JEPA.

#results((1fr, 65pt, 62pt, 60pt, 52pt),
  [Planner change], [Success], [Lost / won], [p50 (s)], [Speedup],
  [DINO · independent, 96], [18 → 11], [7 / 0], [1.54], [2.25×],
  [DINO · held, 96], [18 → 13], [6 / 1], [1.37], [2.77×],
  [*DINO · elite exit, 300*], [*17 → 18*], [*0 / 1*], [*2.44*], [*1.105×*],
  [JEPA · elite exit, 300], [16 → 16], [0 / 0], [2.56], [1.002×],
)
#labelnote[*Table 3.* Each row compares the v3.1 run in its own session to the named change. Success counts are out of 21. Timing is relative to that session's v3.1. These estimates must not be multiplied by the historical speedups in Table 1.]

== Where does the time go?
With DINO-WM, the exit fired in 11 episodes and removed 27 of 213 CEM rounds, including restarts in the denominator. The two arms triggered seven restarts each. Candidate evaluations fell from 66,588 to 58,488. Total planning time fell from 64.80 to 57.59 seconds. Median latency fell from 2.71 to 2.44 seconds, while the 95th percentile was nearly unchanged (4.30 versus 4.32 seconds).

#image("figures/rounds.svg", width: 100%, alt: "Rounds saved by all-ten handoff on each development case")
#labelnote[*Figure 5. CEM rounds saved by the all-ten exit.* Each column compares the same episode with v3.1. Dots mark no change. The exit saved rounds on 11 of 21 DINO cases and 10 of 21 JEPA cases.]

== A reversal near the success boundary
DINO v3.1 returned the same CEM minimum on all 21 episodes in the two runs but the final selected cost agreed exactly on only three. On episode 6, its position error moved from 19.899 to 20.013 across runs, straddling the cutoff of 20. The new exit achieved 19.696. This single reversal accounts for the observed net gain. No claim of higher success follows from it. The paired interval for the exploratory difference is [0.00, 14.29] pp and cannot capture unobserved failure modes or run-to-run variation.

== Why does JEPA show almost no change at the median?
JEPA-WM saved 24 of 225 rounds, with eight restarts per arm. Total time fell from 59.49 to 54.62 s. Only 10 of 21 episodes switched early. Among those, the median paired ratio was 1.30×, close to DINO's 1.32× on 11 of 21. In both complementary groups the median was 1.00×. DINO's median therefore falls inside the affected group and JEPA's falls outside it. These are descriptive subgroups defined by the intervention. JEPA's median position error rose from 8.40 to 10.13 despite unchanged success.

#pagebreak()
= A faster median can hide reversals
We froze the all-ten exit and repeated the full comparison on the 96-episode Push-T manifest with DINO-WM. We ran 24 episodes on each of four RTX 5090s. Each device used all six execution orders four times. After a pause at 42 episodes we verified the manifest, planner, seeds, device assignments and ordering, warmed up again and ran the remaining 54 episodes. Each completed prefix is byte-identical to the corresponding original log.

#results((1fr, 51pt, 56pt, 57pt, 57pt, 74pt),
  [Planner], [Solved], [p50 (s)], [p95 (s)], [Sum (s)], [Speedup],
  [Full BF16 CEM], [61], [14.089], [14.508], [1,358.35], [1.00×],
  [Hybrid v3.1], [64], [2.967], [4.601], [300.07], [4.75×],
  [All-ten exit], [61], [2.465], [4.662], [268.24], [5.80×],
)
#labelnote[*Table 4.* DINO-WM, 96 paired episodes. Sums count synchronized planning seconds across devices. The paired median speedups have trajectory-bootstrap 95% intervals of [4.35, 5.19] and [5.25, 6.43] against full CEM.]

#results((1fr, 65pt, 60pt, 92pt, 76pt),
  [Comparison], [Lost / won], [Δ (pp)], [95% CI (pp)], [Speedup],
  [v3.1 vs. full], [4 / 7], [+3.13], [−2.56, 8.82], [4.75×],
  [All-ten vs. full], [5 / 5], [0.00], [−5.62, 5.83], [5.80×],
  [All-ten vs. v3.1], [3 / 0], [−3.13], [−6.67, 0.00], [1.016×],
)
#labelnote[*Table 5.* Marginal speedups do not compose. The median of paired ratios against v3.1 differs from the ratio of two medians against full CEM.]

== Where did the development result break?
On the 21 development cases, a direct three-arm test gave 14, 17 and 18 successes for full, v3.1 and all-ten planning, respectively. All-ten achieved 5.72× speedup over full planning. On the 96 validation cases, the exit fired on 42, cutting time on that subset from 115.31 to 83.45 s (median ratio 1.37×). The two hybrids solved 39 and 36 episodes in this subset. On the other 54, both solved 25, with a median ratio of 1.00×. The all-ten rule lost episodes 17, 54 and 84 against v3.1, with no compensating wins. Its median position error increased from 11.54 to 13.42 and its median angle error from 2.17 to 2.72 degrees.

The exit eliminated 118 of 975 CEM rounds and reduced candidate evaluations from 304,500 to 269,100. Total time fell 10.61% against v3.1. Both planners restarted on the same 29 episodes, where v3.1 spent 120.87 seconds including the initial search and solved four. This observation motivates trying a different sampling distribution before paying for the full search. It does not measure the causal benefit of a restart.

== A controlled width reduction
We halved the population to 150 and varied both the number of retained samples and the temporal covariance. With independent draws, retaining ten or five elites yielded 15 and 12 successes on 21 development episodes. Positive within-block correlation gave 15 for either count. The concurrent v3.1 solved 18. Both correlated variants recovered two successes that v3.1 missed, suggesting that a useful complementary proposal can be a poor standalone controller.

#image("figures/width.svg", width: 100%, alt: "At half width, correlated exploration recovered three successes when keeping five elites.")
#labelnote[*Figure 6. Halving search width.* Changing the noise structure recovered three successes in aggregate with five elites. All four settings still solved fewer cases than the full-width hybrid.]

#pagebreak()
= A small first attempt with selective retries
The reduced-width planner occasionally solved cases that defeated the full hybrid. We therefore ask whether a cheap attempt should be allowed to finish the task on its own and request v3.1 otherwise. A retry increases the cost of that particular episode. It can only save total time if enough other episodes finish cheaply.

== Preserving motion at two time scales
The predictor consumes five primitive actions per time step. Independent Gaussian exploration lets the five actions cancel. Exact repetition removes all within-block variation. For each of the two control coordinates, draw $z$ with five independent standard normal entries and use
#block(fill: frost, inset: 6pt, width: 100%)[
  $ epsilon_i = (z_i + (sqrt(6) - 1) overline(z)) / sqrt(2), quad i = 1, ..., 5. $
]
Each entry has variance one and distinct entries have covariance one half before scaling or clipping. Their average has variance 0.6, compared with 0.2 for independent exploration and 1 for repetition. This retains variation at both resolutions. Temporal correlations have precedent in iCEM #link("https://proceedings.mlr.press/v155/pinneri21a.html")[[8]], which shapes the noise spectrum. Our correlation structure is confined to each predictor step.

#image("figures/correlation.svg", width: 100%, alt: "Analytical 5 by 5 correlation matrices for one coordinate within a block.")
#labelnote[*Figure 7. How much motion survives averaging?* Each square pairs two of the five actions in one block. Darker cells indicate stronger correlation. The diagonal is always one. The values describe the noise before clipping.]

== Decision rule
We draw 150 candidates, retain five and apply the original v3.1 handoff and Adam refinement, including the perturbation check. This first attempt has no restart of its own. Let $J_p$ be its selected cost and $b_p$ its first-round minimum. We test two retry rules, $J_p > 0.45 b_p$ (relative) and $J_p > 0.10$ (fixed). The fixed threshold is calibrated on DINO-WM development costs and has no assumed transfer to other models.

When the rule fires, we restore the planner generator's initial state, run v3.1 with its original restart policy, and return the plan with lower predicted cost. Both searches are timed. No simulator state or execution outcome enters the decision. For an episode with first-attempt time $t_p$, retry indicator $r$ and fallback cost in seconds $t_f$, total planning time is approximately $t_p + r t_f$. The observed median therefore depends strongly on the fraction of retries.

#results((1fr, 54pt, 56pt, 54pt, 54pt, 59pt),
  [Development · DINO], [Solved], [Lost / won], [Sum (s)], [p95 (s)], [vs. v3.1],
  [Hybrid v3.1], [17/21], [—], [63.19], [4.29], [1.00×],
  [Small, own restart], [15/21], [4 / 2], [28.80], [1.92], [2.23×],
  [Relative retry], [19/21], [1 / 3], [47.28], [5.23], [2.23×],
  [Fixed retry], [19/21], [0 / 2], [54.06], [5.21], [1.96×],
)
#labelnote[*Table 6.* Both retry rules were frozen after development. The small standalone control retains its own five-round restart. Each comparison uses four cyclic execution orders on two GPUs.]

Relative and fixed rules retried seven and nine episodes, respectively. All retry first-round minima matched the corresponding standalone hybrid. On episode 11, floating-point differences around the hybrid's internal restart threshold led to five extra rounds in both retries. A common random stream does not guarantee bitwise agreement in the refinement path.

#pagebreak()
= Direct evaluation of selective retries
On each manifest we ran 48 episodes per GPU, cycling through four orders. Every arm occupied each position twelve times per GPU. Each episode shared one GPU across all arms. Other processes joined the first pair of GPUs during the run, so absolute times vary between sessions. We retained all episodes. The second sample used the same frozen planners and a new draw of start offsets and seeds. It contains 91 distinct trajectory–offset pairs. Three starts match the first sample, and 91 of 96 windows share frames with it.

#results((1fr, 46pt, 52pt, 56pt, 52pt, 85pt),
  [Seed · policy], [Solved], [p50 (s)], [p95 (s)], [vs. full], [95% CI (pp)],
  [1 · Full CEM], [61], [14.14], [25.40], [1.00×], [—],
  [1 · Hybrid v3.1], [64], [3.29], [6.05], [4.92×], [−2.56, 8.82],
  [1 · Relative], [62], [1.13], [5.89], [12.59×], [−7.50, 9.09],
  [*1 · Fixed*], [*65*], [*2.30*], [*8.19*], [*9.74×*], [*−3.77, 11.46*],
  [2 · Full CEM], [57], [14.40], [14.52], [1.00×], [—],
  [2 · Hybrid v3.1], [59], [3.06], [4.98], [4.73×], [−3.64, 7.87],
  [2 · Relative], [62], [1.23], [5.93], [11.67×], [−2.06, 13.54],
  [*2 · Fixed*], [*64*], [*1.25*], [*5.95*], [*11.52×*], [*0.00, 15.00*],
)
#labelnote[*Table 7.* Each interval is the success-rate difference from full search on the same manifest. The fixed rule lost seven and gained eleven successes against full CEM on seed 1. It lost five and gained twelve on seed 2. Only seed 2 cleared the margin for either retry rule.]

== What did the retries cost?
#results((1fr, 60pt, 66pt, 52pt, 65pt, 55pt),
  [Seed · rule], [Retries], [Lost / won], [vs. v3.1], [Sum (s)], [Saved],
  [1 · Relative], [31/96], [9 / 7], [2.18×], [237.92], [30.4%],
  [1 · Fixed], [45/96], [6 / 7], [1.74×], [304.66], [10.9%],
  [2 · Relative], [36/96], [6 / 9], [2.24×], [244.39], [23.0%],
  [2 · Fixed], [40/96], [3 / 8], [2.09×], [259.28], [18.3%],
)
#labelnote[*Table 8.* All comparisons here are against the concurrent hybrid. Its total planning times were 341.94 and 317.22 s. Full CEM took 1,568.27 and 1,384.18 s. Relative to full CEM, the fixed rule saved 80.57% and 81.27% of the summed time.]

#image("figures/retry-share.svg", width: 100%, alt: "Episodes requiring retries account for a minority of cases but a majority of planning time.")
#labelnote[*Figure 8. Retries concentrate the cost.* Both scales span 0–100%. The time share counts the entire call on episodes that retried, including their first attempt.]

For seed 1, the fixed rule solved 44 of 51 direct returns and 21 of 45 retries. Median times were 1.09 and 4.87 s. For seed 2, the corresponding counts were 53 of 56 and 11 of 40, with medians of 1.09 and 5.01 s. The retry group contains cases selected for high model cost, so this breakdown does not isolate a causal effect of retrying.

== How fragile is a large median speedup?
Removing one trajectory at a time moved the fixed rule's median speedup between 4.52× and 10.28× on seed 1. Its bootstrap interval was [3.62, 12.50]×. The corresponding interval for seed 2 was [3.89, 13.07]×. On seed 1, splitting at the 75th percentile of reference time gave speedups of 9.86× in the faster three quarters and 9.40× in the slowest quarter. No adjustment for concurrent load removes all within-episode timing noise.

#pagebreak()
= Interpretation and limitations
The experiments differentiate two ways of saving predicted transitions. A smaller sampling population exposes the current round to fewer proposals, including before the planner has a good solution. Testing every elite against the same relative target leaves the early draws intact and moves the switch only when evidence accumulates. This interpretation is consistent with the DINO development comparisons. A causal account would additionally need matched-budget controls, including fixed switches with the same average number of rollouts, and a comparison of the best and tenth-best cost tests.

An execution-only probe provided a useful check on numerical equivalence. On the first DINO development episode we scored the same initial 300 actions in batches of 300 and 20. Over four synchronized repeats after warm-up, median scoring time fell from 259.8 to 247.0 ms. The top ten overlapped completely, yet none of the 300 costs matched exactly (maximum absolute difference about 0.00105). We did not adopt this change. A one-round ranking test cannot establish decision equivalence over an adaptive search.

The fixed rule raised median position error from 11.54 to 13.14 and from 11.74 to 12.46 against v3.1. Median angle error moved from 2.22 to 2.45 and from 2.64 to 2.39 degrees. A binary threshold can conceal changes in continuous accuracy. The peak allocated GPU memory of the fixed rule was 5.05 GB, compared with 3.80 GB for full CEM.

All Push-T manifests draw from the same 21 source trajectories. No development starting offset matches a validation start on the same trajectory, but 19 development windows share frames with an original validation window. The original 96 validation episodes contain 91 distinct trajectory–offset pairs and 96 distinct planning seeds. Clustering accounts for repeated observations in the reported intervals. It cannot establish generalization to unseen trajectories or remove selection effects from inspecting multiple configurations. The archived even/odd execution order was fixed within each of the four strided shards for v3.1. The fresh comparisons rotate order locally.

Full-budget held-action CEM and matched-cost hybrid controls would clarify the contribution of the switch. New trajectories and repeated execution seeds are needed to quantify generalization and numerical variability. All intervals are descriptive and unadjusted for the comparisons made during development.

= Conclusion
The order of search matters. Starting small delivered the largest median speedups, but neither small-first retry rule cleared the success margin on the original manifest. Starting wide and adding a correlated attempt before a restart cleared that margin in the exploratory follow-up. Its advantage against v3.1 was smaller and came with a longer tail. A prospective test on unseen trajectories is needed before treating either policy as a general replacement.

#heading(numbering: none)[References]
#set text(size: 9.5pt)
#set par(leading: .42em, spacing: .55em)
#link("https://arxiv.org/abs/2411.04983")[[1] Zhou et al. DINO-WM: World Models on Pre-trained Visual Features enable Zero-shot Planning. arXiv:2411.04983, 2024.]

#link("https://arxiv.org/abs/2512.24497")[[2] Terver et al. What Drives Success in Physical Planning with Joint-Embedding Predictive World Models? arXiv:2512.24497, 2025.]

#link("https://arxiv.org/abs/2004.08763")[[3] Bharadhwaj, Xie and Shkurti. Model-Predictive Control via Cross-Entropy and Gradient-Based Optimization. arXiv:2004.08763, 2020.]

#link("https://arxiv.org/abs/2112.07746")[[4] Huang et al. CEM-GD: Cross-Entropy Method with Gradient Descent Planner for Model-Based Reinforcement Learning. arXiv:2112.07746, 2021.]

#link("https://proceedings.mlr.press/v306/psenka26a.html")[[5] Psenka et al. Parallel Stochastic Gradient-Based Planning for World Models. ICML, 2026.]

#link("https://arxiv.org/abs/2611.41001")[[6] Yin et al. Measuring the Planner in Latent World Model Evaluation. arXiv:2611.41001, 2026.]

#link("https://arxiv.org/abs/2611.27124")[[7] Tian, Wen and Li. A Plan or an Adversarial Example? A Round-Trip Check for Latent World Models. arXiv:2611.27124, 2026.]

#link("https://proceedings.mlr.press/v155/pinneri21a.html")[[8] Pinneri et al. Sample-efficient Cross-Entropy Method for Real-time Planning. CoRL, PMLR 155, 2021.]

#pagebreak()
#set text(size: 11pt)
#set par(leading: .57em, spacing: .9em)
#heading(numbering: none)[Appendix. Proposal order and control experiments]
We asked whether the low-cost search should come first or be reserved for episodes in which wide search struggles. This follow-up was designed after observing the main comparisons. Its estimates are exploratory. Each group in Table 9 used its own same-session v3.1 reference on the same 21 development episodes. Group A separates two candidate counts within the elite set, group B varies the switch criterion, and group C changes the order of the searches.

#results((1fr, 54pt, 60pt, 52pt, 58pt),
  [DINO-WM development], [Solved], [Lost / won], [Speedup], [Saved],
  [A · Independent, top ten], [15/21], [4 / 1], [1.73×], [38.7%],
  [A · Independent, top five], [12/21], [7 / 1], [2.26×], [53.3%],
  [A · Correlated, top ten], [15/21], [5 / 2], [2.16×], [49.9%],
  [A · Correlated, top five], [15/21], [5 / 2], [2.26×], [54.7%],
  [B · Third cost, round 5], [17/21], [1 / 0], [1.24×], [16.9%],
  [B · Third and mean, round 5], [17/21], [1 / 0], [1.09×], [10.3%],
  [B · Third and mean, round 2], [18/21], [0 / 0], [1.10×], [13.0%],
  [C · Third and mean, round 2], [18/21], [0 / 1], [1.11×], [10.7%],
  [C · Add a correlated attempt], [20/21], [0 / 3], [1.11×], [4.3%],
)
#labelnote[*Table 9.* Group A draws 150 candidates. Groups B and C start with 300 candidates per round. Their references solved 18, 18 and 17 episodes for A, B and C, respectively. Saved is the change in total time. The order-statistic threshold is always 45% of the first-round minimum.]

#heading(level: 2, numbering: none)[Why the third smallest cost?]
The eight Adam starts use the updated mean and the top three samples. A cheaper switch might require just the three sample costs to clear the target. For a second check we use the incoming mean, already evaluated in the first candidate slot. The updated mean used by Adam has yet to be scored. The earliest round in Table 9 applies only to the extra test. The original v3.1 stop remains available from round five.

#heading(level: 2, numbering: none)[Trying a different proposal before a wide restart]
When the third-cost and incoming-mean policy would trigger a restart, we first evaluate the small correlated search with its restart disabled. We keep the lower selected cost. If the result still exceeds the original restart threshold, we restore the wide search's generator and run its usual restart. In group C, seven episodes tried the extra proposal, two retained it, and five still ran the wide restart. Total time fell from 63.38 s to 60.67 s against v3.1, while p95 increased from 4.34 s to 5.23 s.

#heading(level: 2, numbering: none)[A follow-up on the original 96 episodes]
In a two-arm replay on shared GPUs, the wide-first policy solved 65 episodes against v3.1's 64. It lost six successes and gained seven, giving a paired difference interval of [−4.44, 6.82] pp. It was faster on 71 episodes, with a 1.185× median speedup (95% interval [1.132, 1.249]×). Total time fell 9.07%, while p95 rose from 7.81 to 9.26 s. Of 29 correlated attempts, 16 supplied the final plan. Twenty episodes still executed the original restart.

#results((1fr, 54pt, 56pt, 56pt, 65pt, 61pt),
  [Separate paired run], [Solved], [p50 (s)], [p95 (s)], [Sum (s)], [Speedup],
  [Full BF16 CEM], [61/96], [14.153], [14.537], [1,364.98], [1.00×],
  [*Wide first*], [*65/96*], [*2.243*], [*5.193*], [*272.97*], [*6.41×*],
)
#labelnote[*Table 10.* Four GPUs, each with 12 runs per order. The paired median speedup interval was [5.24, 6.54]×. The ratio of summed times was 5.00×. All 96 episodes were faster.]

Wide-first lost six and gained ten successes against full CEM. Its lower interval bound cleared the project margin by 0.47 pp. Median position error rose from 11.90 to 13.06 and median angle error from 2.43 to 2.90 degrees. Both wide-first runs agreed on every binary outcome and every restart decision. This policy was selected after examining prior results and has only been evaluated on the original manifest.
