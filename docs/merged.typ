#set document(title: "When a Faster Planner Should Keep Its Search Width")
#set page(paper: "a4", margin: (x: 22mm, top: 21mm, bottom: 21mm),
  header: context if counter(page).get().first() > 1 {
    set text(size: 8pt, fill: rgb("#466174"))
    [FROZEN WORLD MODELS #h(1fr) PLANNING AND CONTROL  /  WORKING PAPER]
  }, footer: context {
    set text(size: 8.5pt, fill: rgb("#466174"))
    [Research draft  ·  14 December 2026 #h(1fr) #counter(page).display("1 / 1", both: true)]
  })
#set text(font: "Libertinus Serif", size: 11pt, lang: "en")
#set par(justify: true, leading: .56em)
#set heading(numbering: "1.1")
#let ink = rgb("#12334b")
#let teal = rgb("#086d69")
#let pale = rgb("#e6f3f0")
#let rust = rgb("#aa4a27")
#let gray = rgb("#e4ebee")
#let blue = rgb("#395e9b")
#show heading: it => block(above: 13pt, below: 7pt, text(fill: ink, it))
#let cap(body) = block(above: 5pt, below: 9pt, text(size: 9.5pt, fill: ink, body))
#let note(body) = block(fill: pale, inset: 11pt, width: 100%, body)
#let data = json("acceptance.json")
#let groups = data.groups
#let metric(group, arm: "spectral300") = groups.at(group).versus_base.at(arm)
#let lists = ("val96_seed1_r8", "main96")
#let key(i) = "ablation/" + lists.at(i)
#let m(i, a) = metric(key(i), arm:a)
#let rnd(x, d:2) = str(calc.round(x, digits:d))
#let tab(widths, ..cells) = {
  set text(size: 9.5pt)
  table(columns: widths, align: (col, row) => if col == 0 {left} else {right},
    fill: (_, y) => if y == 0 {ink} else if calc.odd(y) {rgb("#f2f6f7")},
    stroke: none, inset: (x: 4.5pt, y: 4pt),
    ..cells.pos().enumerate().map(((i, elem)) => if i < widths.len() {text(white, weight: "bold", elem)} else {elem}))
}
#let bar(n, max-n, color) = box(width:100%,height:6pt,fill:gray,
  rect(width: n / max-n * 100%, height:6pt,fill:color,stroke:none))
#let diamond(v, lo:-32, hi:32) = box(width:100%,height:13pt,{
  let pos(x) = (x - lo) / (hi - lo) * 100%
  let c = if v.verdict == "pass" {teal} else {rust}
  place(left+top, dx:pos(-3), line(end:(0pt,13pt),stroke:(paint:rust, thickness:.65pt, dash:"dashed")))
  place(left+top, dx:pos(0), line(end:(0pt,13pt),stroke:gray+.8pt))
  place(left+top, dx:pos(v.ci_pp.first()),dy:6.5pt,
    line(length:pos(v.ci_pp.last())-pos(v.ci_pp.first()),stroke:c+1.6pt))
  place(left+top, dx:pos(v.delta_pp)-2.5pt, dy:4pt, circle(radius:2.5pt,fill:c))
})
#let palette = ("spectral96", "spectral150", "spectral300")
#text(size: 9pt, fill: teal, weight: "bold")[RESEARCH DRAFT   /   TEST-TIME PLANNING]
#v(6pt)
#text(size: 25pt, weight: "bold", fill: ink)[When a Faster Planner Should #linebreak()Keep Its Search Width]
#v(4pt)
#text(size: 13.5pt, fill: teal)[Temporally correlated proposals and refinement in frozen world models]
#v(9pt)
#note[
*Abstract.* How much search can a planner remove without losing control accuracy? We combine correlated exploration, a fast predictor and multi-start Adam. On two DINO-WM Push-T lists sharing 21 source trajectories, keeping 300 candidates per round raised success from 61 to 75 and from 58 to 74 out of 96. Paired speedups were *8.52×* and *7.51×* over full BF16 CEM on an RTX 5090. With JEPA-WM on the first list, 150 candidates yielded *47.08×* and 71 successes against 61. A 185-origin stress test favored the narrower policy. No fixed setting passed across both models and benchmarks. In exploratory MetaWorld runs, a local feedback controller gained 18 successes out of 48 on each task at *6.20×* and *26.14×*.
]
= Which speedups survive a quality constraint?
The planner receives a start image and a target pose shown as an image. It chooses 30 actions for pushing a T-shaped object. One mistake early in the sequence can change every subsequent contact. We measure success in the simulator after executing the entire plan.
#v(5pt)
#{
  set text(size:9.5pt)
  grid(columns:(54pt, 1fr, 36pt, 44pt, 1.2fr, 66pt),column-gutter:6pt,row-gutter:5pt,align:(left+horizon,left+horizon,right+horizon,right+horizon,left+horizon,right+horizon),
    [*List / width*],[*Paired speed*],[],[*Solved*],[*Success change (pp)*],[*95% interval*],
    ..range(2).map(i => palette.map(a=>{
      let v=m(i,a)
      let w=a.slice(8)
      (text(fill:ink,weight:"bold",if i==0 {"A   "+w} else {"B   "+w}),
       bar(v.speedup,20,if v.verdict=="pass" {teal} else {blue}),
       [#rnd(v.speedup)×],[#v.success/96],diamond(v),
       [#rnd(v.ci_pp.first(),d:1) to #rnd(v.ci_pp.last(),d:1)])
    })).flatten())
}
#cap[*Figure 1. Width controls the trade-off.* A is the original 5090 list, B the main branch list. Dots show percentage-point differences relative to each list’s full CEM. Whiskers give trajectory-bootstrap intervals. We require a lower endpoint above −3 pp (dashed), at least as many successes as the reference and a median speedup of at least 1.5×.]
= Measuring planning time
Each trial fixes the environment, goal and planning seed, rotates method order within a GPU shard, warms each method and synchronizes the device around the act call. The timer includes encoding the current observation. Target encoding, physics replay and compilation fall outside it. Each speedup is the median of within-episode time ratios.
#tab((1.1fr,1fr,1fr,1fr,1fr,1fr),[List],[Base P50],[Ours P50],[Ours P95],[Batch gain],[Peak GB],
  ..range(2).map(i=>{let v=metric(key(i)); (if i==0 {[A]} else {[B]}, [#rnd(v.ref_p50) s],[#rnd(v.p50) s],[#rnd(v.p95) s],[#rnd(v.batch_speedup)×],[#rnd(v.ref_peak_gb) → #rnd(v.peak_gb)])}).flatten())
#cap[*Table 1.* Batch gain divides total times. Both lists contain 96 faster calls. The faster predictor and batched refinement increase peak allocated memory.]
#pagebreak()
= How temporal structure changes a search
The reference runs 30 rounds of the cross-entropy method (CEM), each with 300 candidates and ten elites. At six model steps per plan, this requires 9,000 candidate rollouts. We keep the original action resolution, reward proxy and model weights. We change how candidates are drawn, scored and refined.
== Exploration in physical time
For each action coordinate we draw 30 independent standard Gaussian values. In the discrete Fourier domain we multiply frequency bin $k$ by $1 / max(1,k)$ for $k=0,...,15$. We invert the real transform and normalize by the square root of the expected output variance. This makes neighboring time steps move together. The sequence then becomes six groups of five 2D actions. Each optimizer variable remains free during refinement.
#v(4pt)
#{
  let corr(t) = {
    let c(k) = calc.cos(360deg * t * k / 30) / calc.pow(calc.max(1,k),2)
    let energy = 1 + 1/225 + 2*range(1,15).map(k=>1/(k*k)).sum()
    (1+c(15)+2*range(1,15).map(c).sum())/energy
  }
  set text(size:9pt,fill:ink)
  let cell(x) = rect(height:10pt,width:100%,fill:color.mix((white,(1 - calc.abs(x))*100%),(if x < 0 {rust} else {teal},calc.abs(x)*100%)),stroke:none)
  grid(columns:(87pt,1fr),row-gutter:4pt,align:left+horizon,
    [*Independent*], grid(columns:(1fr,)*30,gutter:.6pt,..range(30).map(i=>cell(if i==10 {1} else {0}))),
    [*Within one block*],grid(columns:(1fr,)*30,gutter:.6pt,..range(30).map(i=>cell(if i==10 {1} else if i > 10 and i < 15 {0.5} else {0}))),
    [*Full horizon*],grid(columns:(1fr,)*30,gutter:.6pt,..range(30).map(i=>cell(corr(i - 10)))),
    [], grid(columns:(1fr,)*6,align:center,..range(6).map(i=>[step #(i+1)])))
}
#cap[*Figure 2. Correlation with physical action 11 before clipping.* Teal indicates positive correlation and orange indicates negative correlation. The middle row illustrates the older block proposal. Circular filtering also couples the ends of the horizon.]
== Scoring and handing off to Adam
The half-precision predictor uses scaled dot-product attention, reuses first-frame keys and values at the second step, and returns the terminal representation for the final-state objective. The initial minimum defines a target at 45% of that cost. Starting at round two, both the third-best sample and the incoming mean must meet the target to trigger early refinement. The original contraction and improvement checks apply from round five. Sampling always stops by round 14.
#v(4pt)
#grid(columns:(1fr,1fr,1fr),gutter:7pt,
  block(inset:8pt,fill:pale)[*1  Explore* #linebreak()300 samples per round. Fit the next distribution to the top ten.],
  block(inset:8pt,fill:gray)[*2  Refine* #linebreak()Eight starts. Ten Adam updates. Check eight local perturbations.],
  block(inset:8pt,fill:pale)[*3  Restart if needed* #linebreak()Above target, resample for five rounds and refine again. Keep the lower cost.])
#cap[*Figure 3. The 300-candidate policy.* Multiple starts include the fitted mean and sampled elites at different learning rates. A local perturbation check can return the best mean-initialized plan when a sampled solution appears brittle.]
== Where the work went
On A and B the primary search averaged 5.21 and 5.40 rounds. There were 28 and 29 restarts. A refinement pass scores 8 × 11 plans plus eight perturbations. Including restarts, the average counts were 2,124 and 2,197 per call. These counts do not price backward passes. The synchronized timing in Table 1 includes them.
#pagebreak()
= What does each component buy?
Every control in this section starts from the same observation and goal. In each list the tied-width samplers share the initial Gaussian draws. They can stop at different rounds. The contribution of a component includes any change it causes in later search.
#let effect(i, src, dst) = groups.at(key(i)).controls.find(x=>x.ref==src and x.arm==dst)
#let contrasts = (("Coloring", "quick150", "spectral150"), ("Adam", "no_adam", "adam_only"),
  ("Local check", "adam_only", "no_restart"), ("Restart", "no_restart", "spectral150"),
  ("Early handoff", "no_gate", "spectral150"), ("Width 150 → 300", "spectral150", "spectral300"))
#let flips(v) = box(width:100%,height:13pt,{
  let n=v.gained.len()
  let lost=v.lost.len()
  let x=35%
  let unit=2.24%
  place(left+top,dx:x,dy:3pt,rect(width:n*unit,height:7pt,fill:teal,stroke:none))
  place(left+top,dx:x - lost*unit,dy:3pt,rect(width:lost*unit,height:7pt,fill:rust,stroke:none))
  place(left+top,dx:x,line(end:(0pt,13pt),stroke:ink+0.65pt))
})
#v(6pt)
#{
 set text(size:10pt)
 grid(columns:(87pt,1fr,52pt,1fr,52pt),column-gutter:6pt,row-gutter:6pt,align:(left+horizon,left+horizon,right+horizon,left+horizon,right+horizon),
    [*Intervention*],[*A   Lost   /   Gained*],[*Net*],[*B   Lost   /   Gained*],[*Net*],
    ..contrasts.map(c=>{
      let a=effect(0,c.at(1),c.at(2))
      let b=effect(1,c.at(1),c.at(2))
      (text(fill:ink,c.first()),flips(a),[#a.ref_success → #a.success],flips(b),[#b.ref_success → #b.success])
    }).flatten())
}
#cap[*Figure 4. Changes in executed success out of 96.* Each row compares two configurations. Orange bars count lost successes, green bars count gains. All rows except the last use 150 candidates per round. Each contrast has its own reference.]
== The strongest effects
At width 150, replacing independent noise with full-horizon temporal filtering raised success by 13 and 16 episodes. Keeping the elite fraction fixed while doubling width added a further 13 on each list. This change doubled the number of elites from five to ten. The experiment cannot attribute the gain to width alone.
#tab((1.5fr,1fr,1fr,1fr,1fr),[Component],[A · P50 ratio],[A · time saved],[B · P50 ratio],[B · time saved],
  ..contrasts.map(c=>{
    let a=effect(0,c.at(1),c.at(2))
    let b=effect(1,c.at(1),c.at(2))
    (c.first(), [#rnd(a.speedup)×],[#rnd(a.time_saved_pct,d:1)%],[#rnd(b.speedup)×],[#rnd(b.time_saved_pct,d:1)%])
  }).flatten())
#cap[*Table 2.* The ratio is the median of paired speedups. Time saved is the percentage reduction in summed call times. Negative values indicate additional time.]
== Refinement, early exit and restarts
The gradient-free control returns the best CEM sample. Adding Adam solves 11 and 14 extra episodes before any perturbation checks. Enabling the local check then loses two net successes on A and one on B. All three of these controls disable restarts to avoid confounding later random draws.

Restarts recover seven and six episodes with no new losses in these two comparisons. Their cost is easy to miss. Median paired speedup is nearly unchanged, yet cumulative planning time increases by 32% and 36%. Early handoff saves only 5% and 4% in aggregate against the original stopping rule.
#note[*Interpretation.* Low latency on a typical call and a low cost for the full workload are different objectives. At this width, disabling retries improves the latter but loses recoverable episodes.]
#pagebreak()
= Can we narrow the search after two rounds?
The first width comparison suggested that the planner needs broad exploration. One explanation is that the first two rounds find the right region and later rounds just refine it. We tested this by keeping 300 samples for two rounds, then drawing 150 while retaining ten elites. Fresh restarts still use 300. We also repeated the component controls on these same lists. These are exploratory experiments on DINO-WM.
#let wide(i) = "wide/" + lists.at(i)
#let effects = (("Coloring","quick3","spectral300"),("Adam","wide_no_adam","wide_adam_only"),("Local check","wide_adam_only","wide_no_restart"),("Restart","wide_no_restart","spectral300"),("Early handoff","wide_no_gate","spectral300"),("Narrow after two","spectral300","taper"))
#let change(i,c) = groups.at(wide(i)).controls.find(v=>v.ref==c.at(1) and v.arm==c.last())
#v(4pt)
#{
  set text(size:9.5pt)
  let wing(v) = box(width:100%,height:11pt,{
    let mid=43%
    let u=2.6%
    place(left+top,dx:mid - u*v.lost.len(),dy:2pt,rect(width:u*v.lost.len(),height:7pt,stroke:none,fill:rust))
    place(left+top,dx:mid,dy:2pt,rect(width:u*v.gained.len(),height:7pt,stroke:none,fill:teal))
    place(left+top,dx:mid,line(end:(0pt,11pt),stroke:ink+.6pt))
  })
  grid(columns:(81pt,1fr,44pt,1fr,44pt),column-gutter:6pt,row-gutter:7pt,align:(left+horizon,left+horizon,right+horizon,left+horizon,right+horizon),
    [*Intervention*],[*A   Lost   /   Gained*],[*Counts*],[*B   Lost   /   Gained*],[*Counts*],
    ..effects.map(c=>{
      let a=change(0,c)
      let b=change(1,c)
      (c.first(),wing(a),[#a.lost.len() / #a.gained.len()],wing(b),[#b.lost.len() / #b.gained.len()])
    }).flatten())
}
#cap[*Figure 5. Wide-search ablations.* Orange extends left for lost successes. Green extends right for gains. The first round minimum matched exactly in all wide versus tapered pairs. In the refinement controls, every pre-refinement CEM minimum also matched the full policy.]
#tab((1.45fr,1fr,1fr,1fr,1fr),[Intervention],[A · solved],[A · saved],[B · solved],[B · saved],
  ..effects.map(c=>{
    let a=change(0,c)
    let b=change(1,c)
    (c.first(), [#a.ref_success → #a.success],[#rnd(a.time_saved_pct,d:1)%],[#b.ref_success → #b.success],[#rnd(b.time_saved_pct,d:1)%])
  }).flatten())
#cap[*Table 3.* Each change compares methods run on the same GPU within the same episode. Saved measures time across the batch. The refinement controls disable restarts. The other comparisons retain them except when explicitly testing their effect.]
== Where narrowing fails
Narrowing reached 10.14× and 10.16× against full CEM. On A it solved 64 cases against 75 for the wide policy. The paired change was −11.46 pp with an interval of −18.75 to −3.49 pp. On B it solved 70 against 74, with an interval of −12.12 to +3.26 pp. Only B still passed against Base. Keeping ten elites did not fully compensate for drawing half as many candidates.

The tapered policy ran 38 and 44 restarts, up from 28 and 29. As a result, total savings were only 10.22% and 8.84%. The unchanged wide policy avoided some of those extra searches.
#note[*Which components earn their cost?* Coloring improves both axes against independent sampling at equal width. Refinement and restarts cost more time but recover many successes. The local check adds only one net success on A and none on B.]
#pagebreak()
= What changes after physical execution?
For Push-T we require a terminal position error below 20 and an angular error below 20°. The position metric combines the 2D coordinates of both the pusher and the object. Evaluating the chosen plan in the simulator can reverse the ordering implied by prediction error.
#let switches(r) = {
  let lost=r.lost.len()
  let gained=r.gained.len()
  let both=r.ref_success - lost
  let cells=((both,blue),(gained,teal),(lost,rust),(r.n - both - gained - lost,gray))
  grid(columns:(1fr,)*16,gutter:1.6pt,..cells.map(s=>range(s.first()).map(_=>rect(width:100%,height:10pt,stroke:none,fill:s.last()))).flatten())
  v(4pt)
}
#let tile(i) = {
  let r=metric(key(i))
  text(fill:ink,weight:"bold",if i==0 {"A     61 → 75 successes"} else {"B     58 → 74 successes"})
  v(4pt)
  switches(r)
  text(size:9.5pt)[#(r.ref_success - r.lost.len()) shared · #r.gained.len() gained · #r.lost.len() lost · #(r.n - r.ref_success - r.gained.len()) failed twice]
}
#v(5pt)
#grid(columns:(1fr,1fr),gutter:16pt, tile(0),tile(1))
#cap[*Figure 6. All 96 outcomes per list, grouped by outcome.* Blue indicates a shared success, green a newly solved case, orange a lost one and gray a shared failure. Each tile represents one paired episode. Cells are sorted by outcome within each list.]
== Failures have physical scale
Every lost success on A crosses the position threshold. The five angular errors remain below 20°. On B, two of three losses also cross the angular threshold. A more confident prediction should only trigger a handoff if it leads to a good executed action.
#tab((.85fr,.9fr,1.35fr,1.35fr,1.3fr),[List · ID],[Outcome],[Position error],[Angle error],[Time (s)],
[A · 2],[Gain],[83.82 → 9.41],[0.62° → 0.54°],[14.22 → 1.63],
[A · 4],[Loss],[16.02 → 77.07],[9.35° → 13.05°],[13.92 → 3.18],
[B · 3],[Gain],[148.70 → 5.07],[0.74° → 0.08°],[13.93 → 1.90],
[B · 74],[Loss],[10.00 → 110.39],[1.05° → 131.23°],[14.09 → 1.66])
#cap[*Table 4. A pair of examples per list.* The first gain by episode ID and the loss with the largest position error illustrate the range. Each row moves from full CEM to the 300-wide policy. IDs are local to each list.]
== What uncertainty covers
A contains 91 distinct trajectory-offset pairs. B contains 96. The two sets share no exact starts, but 91 windows in B overlap at least one A window. Resampling episodes independently would ignore these dependencies. Each paired bootstrap sample draws 21 source trajectories with replacement and includes every episode from each selected source. We use 10,000 draws and report the 2.5th and 97.5th percentiles.

The resulting success intervals for the 300-wide policy are +5.26 to +24.18 and +7.61 to +25.74 percentage points. Median speedup intervals are 7.47–8.68× and 7.32–8.54×. These describe two previously used evaluation lists. They do not account for method selection or multiple comparisons.
#pagebreak()
= Can one policy replace both earlier planners?
We ran a separate six-way comparison on one RTX 5090 per list. Each of six cyclic orders occurs 16 times. The reference set includes an adaptive-spectrum iCEM that retains elites and varies the sample count, a mixed-precision strategy that reuses scores during reranking, and a hybrid with an additional rescue search. The released full-budget Base remains the speed denominator.
#let main(i) = "primary/" + lists.at(i)
#let refs = (("Base","base"),("Spectrum","spectrum"),("Reuse 12","reuse12"),("Rescue","rescue"),("Colored 150","spectral150"),("Colored 300","spectral300"))
#v(4pt)
#{
  set text(size:9.5pt)
  let axis(x) = calc.log(x/.25, base:2)/8*100%
  let dot(r) = box(width:100%,height:12pt,{
      let c=if r.verdict=="pass"{teal}else{blue}
      place(left+top,dx:axis(1.5),line(end:(0pt,12pt),stroke:rust+.6pt))
      place(left+top,dx:axis(r.speed_ci.first()),dy:6pt,line(length:axis(r.speed_ci.last()) - axis(r.speed_ci.first()),stroke:c+1.6pt))
      place(left+top,dx:axis(r.speedup) - 2.5pt,dy:3.5pt,circle(radius:2.5pt,stroke:none,fill:c))
  })
  grid(columns:(66pt,1fr,80pt,1fr,80pt),column-gutter:6pt,row-gutter:5pt,align:(left+horizon,left+horizon,right+horizon,left+horizon,right+horizon),
    [*Planner*],[*A   Speed*],[*Ratio · Solved*],[*B   Speed*],[*Ratio · Solved*],
    ..refs.map(c=>{
      let a=metric(main(0),arm:c.last())
      let b=metric(main(1),arm:c.last())
      (c.first(),dot(a),[#rnd(a.speedup)× · #a.success/96],dot(b),[#rnd(b.speedup)× · #b.success/96])
    }).flatten())
}
#cap[*Figure 7. Comparison under matched conditions.* Dots show median paired speedups on a logarithmic scale. Whiskers denote 95% intervals. The vertical line marks 1.5×. Green marks passage against Base on that list only. The 300-wide policy alone passes both lists.]
== The answer depends on the reference
#let rpair(i,r) = groups.at(main(i)).references.find(x=>x.ref==r and x.arm=="spectral300")
#tab((1.35fr,1fr,1fr,1fr,1.15fr,1.5fr),[Reference],[Old (s)],[New (s)],[Speedup],[Solved],[95% Δ (pp)],
  ..range(2).map(i=>refs.slice(1,4).map(c=>{
    let a=rpair(i,c.last())
    (if i==0 {"A · "+c.first()}else{"B · "+c.first()},rnd(a.ref_p50),rnd(a.p50),[#rnd(a.speedup)×],
     [#a.ref_success → #a.success],[#rnd(a.ci_pp.first()) to #rnd(a.ci_pp.last())])
  })).flatten())
#cap[*Table 5. Direct comparison with the 300-wide policy.* Times are medians. The same candidate is faster than all three references on both lists. Compared with Spectrum it gains five cases and loses eight on A, gains eight and loses nine on B.]
The wide policy improves success against Rescue and full CEM. It cannot rule out a loss beyond three percentage points against either Spectrum or Reuse 12. Our stricter rule also requires the observed success count to match or exceed every reference. No tested policy meets this joint criterion.
== How stable are the measurements?
Compared with the three-shard ablation, Base reproduces all action hashes. The 300-wide policy has identical CEM best costs and restart indicators on every pair. Its final actions differ at the byte level in 95 episodes on A and 96 on B. Only A episode 39 changes binary outcome. The position error is 19.999937 in this run and 21.993755 in the ablation, against a strict threshold of 20. Both angle errors are under 7°. We keep each run separate and use the prespecified ablation for width selection.
#pagebreak()
= Does the result survive a change of starts?
The two Push-T validation lists share source trajectories. To probe sensitivity to a different source distribution we scanned 18,685 training rollouts. Grouping by the first five physical coordinates at frame zero left only 185 distinct origins. We removed trajectory IDs in seven earlier planning manifests, picked one remaining trajectory per origin, and sampled a 31-frame window within each trajectory. All 185 starts, goals and demonstration rollouts passed an independent input check.
#let width-tests = ((key(0),"Validation A"),(key(1),"Validation B"),("train185","Training 185"),("subset18","Subset 18"))
#v(4pt)
#{
  set text(size:9.5pt)
  let interval(v) = box(width:100%,height:13pt,{
      let x(y) = (y + 45)/80 *100%
      let col=if v.ci_pp.first()>0 {teal} else {blue}
      place(left+top,dx:x(0),line(end:(0pt,13pt),stroke:ink+.6pt))
      place(left+top,dx:x(v.ci_pp.first()),dy:6.5pt,line(length:x(v.ci_pp.last())-x(v.ci_pp.first()),stroke:col+1.6pt))
      place(left+top,dx:x(v.delta_pp)-2.5pt,dy:4pt,circle(radius:2.5pt,stroke:none,fill:col))
  })
  grid(columns:(72pt,65pt,1fr,44pt,80pt),column-gutter:6pt,row-gutter:7pt,align:(left+horizon,right+horizon,left+horizon,right+horizon,right+horizon),
    [*Source*],[*150 → 300*],[*Change in success*],[*Δ (pp)*],[*95% interval*],
    ..width-tests.map(pair=>{
      let a=groups.at(pair.first()).controls.find(v=>v.ref=="spectral150" and v.arm=="spectral300")
      (pair.last(),[#a.ref_success → #a.success],interval(a),rnd(a.delta_pp),[#rnd(a.ci_pp.first()) to #rnd(a.ci_pp.last())])
    }).flatten())
}
#cap[*Figure 8. Direct effect of increasing width.* Zero marks an equal success rate. Width and elite count double together. The final row selects origins absent from the archived planning manifests. It is a subset of the preceding row. The intervals reflect uncertainty within each source.]
== Why a second reference matters
#let stress-arms = refs + (("Colored 96","spectral96"),("No restart 150","no_restart"))
#tab((1.45fr,.8fr,.9fr,.9fr,1fr,1.35fr),[Method],[Solved],[P50 (s)],[Paired],[Batch],[95% Δ (pp)],
  ..stress-arms.map(c=>{
    let a=metric("train185",arm:c.last())
    (c.first(),str(a.success),rnd(a.p50),[#rnd(a.speedup)×],[#rnd(a.batch_speedup)×],
     if c.last()=="base"{[–]}else{[#rnd(a.ci_pp.first()) to #rnd(a.ci_pp.last())]})
  }).flatten())
#cap[*Table 6. DINO-WM stress test over 185 origins.* Speedups and intervals use full CEM as the reference. The 150-wide policy is faster in all 185 pairs and clears our margin with 29 gained and 19 lost successes.]
The wider policy gains 22 successes and loses 25 relative to the narrower one. The direct quality comparison is inconclusive. The two settings have different evidence against Base, with only the narrower one clearing the margin. Spectrum still solves 23 more episodes than the narrower planner. This gap is larger than on the validation lists.

On the subset of 18 origins, full CEM and width 150 each solve 13 episodes, exchanging one win for one loss. Width 300 solves ten. Neither clears the margin on this small subset.
#note[*Scope.* These are trajectories from the model training partition. Even a new origin for a planning study may have been seen during training. A claim about new environments requires a further test on previously unused evaluation data.]
#pagebreak()
= When a narrower search works
We repeated list A with JEPA-WM on the RTX 5090. Its reference scores all 300 proposals per round in two chunks of 150. It evaluates 9,000 candidates per episode, exactly as in the DINO-WM reference. We preserve the 30 physical actions and the success criterion.
#let jepa(a) = metric("pusht_jepa", arm:a)
#let js = (("Independent 150","quick150"),("No restart 150","no_restart"),("Colored 96","spectral96"),("Colored 150","spectral150"),("Colored 300","spectral300"))
#v(4pt)
#{
 set text(size:9.5pt)
 grid(columns:(79pt,1fr,36pt,40pt,1fr,67pt),column-gutter:6pt,row-gutter:6pt,align:(left+horizon,left+horizon,right+horizon,right+horizon,left+horizon,right+horizon),
    [*Method*],[*Paired speed*],[],[*Solved*],[*Success Δ (pp)*],[*95% interval*],
    ..js.map(pair=>{
      let a=jepa(pair.last())
      (pair.first(),bar(a.speedup,55,if a.verdict=="pass" {teal} else {blue}),
       [#rnd(a.speedup)×],[#a.success/96],diamond(a),[#rnd(a.ci_pp.first(),d:1) to #rnd(a.ci_pp.last(),d:1)])
    }).flatten())
}
#cap[*Figure 9. JEPA-WM on Push-T.* The 96-wide search preserves the total number solved but trades 13 successes for 13 failures. The 150-wide search wins 19 and loses nine. The dashed line marks the −3 pp margin.]
== Two changes that matter at width 150
At equal width, coloring the noise turns 22 failures into successes and loses five. Restarts at this width recover 11 episodes and lose none, at 37.44% higher total cost. Increasing width from 150 to 300 trades nine losses for ten gains, raising total cost by 52.53%. These direct comparisons help explain why width 150 wins here.

The selected planner is faster on 96 of 96 episodes. The interval for the median paired ratio is 43.09–49.05×. Median latency drops from 52.10 s to 1.11 s and peak allocated memory falls from 8.85 GB to 2.28 GB. The 37 restarts contribute to a 2.09 s 95th percentile.
== Why is the speedup so much larger on JEPA-WM?
#let work = ((key(0),"DINO · 150","spectral150"),(key(0),"DINO · 300","spectral300"),
              ("pusht_jepa","JEPA · 150","spectral150"),("pusht_jepa","JEPA · 300","spectral300"))
#tab((1.1fr,1.15fr,1fr,1fr,1fr,1fr),[List A],[Base sum (s)],[Sum (s)],[Work ratio],[Time / unit],[Batch gain],
  ..work.map(w=>{
    let a=metric(w.first(),arm:w.last())
    let q=a.ref_candidates / a.candidates
    (w.at(1),rnd(a.ref_sum_s,d:1),rnd(a.sum_s,d:1),[#rnd(q)×],[#rnd(a.batch_speedup/q)×],[#rnd(a.batch_speedup)×])
  }).flatten())
#cap[*Table 7. Accounting for the batch ratio.* Each row divides total Base time by total candidate time. The work ratio divides the two candidate counts. The remaining factor divides the two measured times per counted candidate. The two factors multiply to the batch gain before rounding.]
Both predictors spend about 205–208 seconds on 96 wide searches. Their full reference times differ by almost a factor of four. DINO-WM and JEPA-WM also differ in how they process the predictor input and batch candidates. The accounting includes encoding, optimization, backward passes and rescoring. Isolating any individual implementation change would require a fixed-budget comparison.
#note[*Deployment choice.* With one width for both Push-T models, 300 meets the criterion on all three comparisons. If the width may depend on the predictor, 150 saves about 71 seconds over the whole JEPA-WM list.]
#pagebreak()
= What breaks in closed-loop control?
We ran the released MetaWorld variants with DINO-WM on Reach and JEPA-WM on Reach-Wall. Each pair shares a frozen task, expert goal and seed. Seven plans control 99 actions after a zero-action reset step. The first five horizons cover 30 physical steps each, the last two cover 25 and 10. Only the first 15 actions are applied before feedback, or nine for the last plan. Base spends 15 rounds of 300 samples on each call. Our cost sums all seven synchronized calls per episode.
#let tasks = ("reach", "wall")
#let choices = (("Base","base"),("Independent 150","quick150"),("No restart 150","no_restart"),("Colored 96","spectral96"),("Colored 150","spectral150"),("Colored 300","spectral300"))
#let hold(r) = box(width:100%,height:9pt,{
  place(left+top,rect(width:r.any_success/48*100%,height:9pt,fill:rgb("#dda77f"),stroke:none))
  place(left+top,rect(width:r.success/48*100%,height:9pt,fill:teal,stroke:none))
})
#v(4pt)
#{
  set text(size:9.5pt)
  grid(columns:(84pt,1fr,44pt,1fr,44pt),align:(left+horizon,left+horizon,right+horizon,left+horizon,right+horizon), column-gutter:6pt,row-gutter:6pt,
    [*Method*],[*Reach*],[*End / Any*],[*Reach-Wall*],[*End / Any*],
    ..choices.map(c=>{
      let a=metric("reach",arm:c.last())
      let b=metric("wall",arm:c.last())
      (c.first(),hold(a),[#a.success / #a.any_success],hold(b),[#b.success / #b.any_success])
    }).flatten())
}
#cap[*Figure 10. Reaching a goal and remaining there.* Each bar spans up to 48 episodes. Green counts terminal successes. Orange counts episodes that met the simulator criterion earlier but finished outside it. We use the terminal flag for selection. The tasks and models differ between panels.]
== The cost of repeating an open-loop decision
#tab((1.45fr,.8fr,1fr,1fr,1fr,1fr),[Method],[End / 48],[P50 (s)],[Speedup],[Restart calls],[Lower pp],
  ..tasks.map(k=>choices.map(c=>{
    let a=metric(k,arm:c.last())
    let label=if c.last()!="base"{c.first()}else if k=="reach"{[*Reach · Base*]}else{[*Reach-Wall · Base*]}
    (label,str(a.success),rnd(a.p50),[#rnd(a.speedup)×],[#a.restart_calls/#a.calls], if c.last()=="base"{[–]}else{rnd(a.ci_pp.first())})
  })).flatten())
#cap[*Table 8. Reach above, Reach-Wall below.* Each speedup uses the Base of its own block. Each lower bound uses 10,000 paired resamples of 48 independent environment seeds. A second search at width 300 runs in 314 of 336 Reach calls and 248 of 336 Reach-Wall calls.]
== No fixed setting clears all four combinations
We ranked the four prespecified variants by their smallest median speedup across five comparisons. DINO-WM Push-T contributes two lists. The wide policy passes three comparisons, the 150-wide policy one, and neither of the other variants passes any. Even the independent control on Reach, with 25 successes versus 19, has a lower limit of −6.25 pp. For Reach-Wall, 15 versus 14 with the wide policy gives −14.58 pp. Neither rules out a loss larger than the agreed margin.
#pagebreak()
= Can a local correction prevent drift?
Many reaching episodes meet the success criterion before the last step. We asked whether smaller translations near the goal reduce subsequent drift. The released input already provides the current and goal hand positions. We use these inputs only at the same seven decision times. There is no access to the success signal, expert commands or simulator reward during planning.
== Damping alone can make things worse
We first attenuated translation near the target. For the colored policy without restarts, the terminal count changed from 20 to 22 on Reach and from 13 to 4 on Reach-Wall. For the independent control it fell from 24 to 6 and from 13 to 2. A small motion can still point away from the target.
== A separate follow-up using hand coordinates
Let $e$ be the target hand position minus the current one and $d_0$ the initial distance. Within half the initial distance, set $g=2 norm(e)/d_0$. With $u$ the planned translation clipped to the environment range, compare pure damping $g u$ with
$ u' = g u + (1-g) 2e / d_0 . $
Outside this region the plan is unchanged. The feedback term uses the shared axes of hand motion and translation commands. We keep the original gripper action. Every method still plans seven times. Timing includes the correction.
#let completed = tasks
#let ctrl = (("Base","base"),("Plan only","no_restart"),("Damping","damp_spectral"),("Feedback","guide_spectral"))
#v(4pt)
#{
  set text(size:9.5pt)
  grid(columns:(72pt,65pt,1fr,52pt,46pt,44pt),column-gutter:6pt,row-gutter:4pt,align:(left+horizon,left+horizon,left+horizon,right+horizon,right+horizon,right+horizon),
    [*Task*],[*Control*],[*End / Any*],[*Counts*],[*P50 (s)*],[*Paired*],
    ..completed.map(t=>ctrl.map(c=>{
      let a=metric("feedback/"+t,arm:c.last())
      (if c.last()=="base"{if t=="wall" {[*Reach-Wall*]} else {[*Reach*]}}else{[]},
       c.first(),hold(a),[#a.success / #a.any_success],rnd(a.p50),[#rnd(a.speedup)×])
    })).flatten())
}
#cap[*Figure 11. Matched feedback experiment.* The fast planner samples 150 colored proposals with restarts disabled. Green counts terminal successes out of 48. Orange counts transient successes. Base is the full BF16 planner rerun in this block.]
#tab((1.1fr,1fr,1fr,1fr,1.3fr,1fr),[Feedback],[Gained],[Lost],[Batch],[95% Δ (pp)],[Activations],
  ..completed.map(t=>{
    let a=metric("feedback/"+t,arm:"guide_spectral")
    (if t=="wall"{[Reach-Wall]}else{[Reach]},str(a.gained.len()),str(a.lost.len()),[#rnd(a.batch_speedup)×],
     [#rnd(a.ci_pp.first()) to #rnd(a.ci_pp.last())],[#a.damped_calls/#a.calls])
  }).flatten())
#cap[*Table 9.* All gain, loss, batch speed and interval comparisons are against the reference in Figure 11. Activations count decision times when the planner adjusted the translation.]
Feedback adds 19 and 21 net successes over the fast planner alone. The paired intervals are +22.92 to +56.25 pp and +27.08 to +60.42 pp. Both aggregate times change by less than 0.2% against the fast planner alone. All 48 target images match the original run on each task.

We introduced this task-specific controller after reviewing earlier failures. The result requires hand coordinates aligned with translation commands. Without a standalone position controller as an additional baseline, we cannot estimate how much of the final performance requires a world model.
#pagebreak()
= A transfer failure inside the optimizer
The same program ran on MI250-series hardware with the same model assets, lists, seeds and paired protocol. Initial and target images matched the 5090 runs. In the first AMD experiment, the unmodified 300-wide policy solved 57 and 55 cases against 62 and 60 for BF16 CEM. Faster inference alone did not preserve quality.
== A controlled backward-pass intervention
In a second AMD run we evaluated both implementations on every episode. Each used FP16 prediction. We multiplied the summed loss by 1,024 during backpropagation, then divided the resulting action gradient by the same factor in FP32 before clipping and updating Adam. A scale of one served as the instrumented control. The CEM best cost and pre-update Adam minimum matched exactly in all pairs on both lists.
#let grad(i) = groups.at("grad/" + lists.at(i))
#v(6pt)
#{
 set text(size:9.5pt)
 grid(columns:(72pt,1fr,33pt,1fr,36pt,45pt),column-gutter:6pt,row-gutter:7pt,align:(left+horizon,left+horizon,right+horizon,left+horizon,right+horizon,right+horizon),
    [*List · scale*],[*Zero gradients*],[],[*Solved out of 96*],[],[*Restarts*],
    ..range(2).map(i => ("grad1","grad1024").map(a=>{
      let w=grad(i)
      let r=w.versus_base.at(a)
      let z=w.diagnostics.at(a).first_grad_zero_frac
      (if i==0 { "A    ×"+a.slice(4) } else { "B    ×"+a.slice(4) },
       bar(z,1,rust), [#rnd(100*z,d:1)%],bar(r.success,96,if a=="grad1"{blue}else{teal}),str(r.success),str(r.restarts))
    })).flatten())
}
#cap[*Figure 12. The first Adam gradient and the final control outcome.* Zero fraction is the median across episodes of the fraction of coordinates exactly equal to zero at the first update. Some gradients may have zero coordinates even when the median fraction is zero.]
#tab((.75fr,1.3fr,1.3fr,1.3fr,1.3fr),[List],[Initial cost],[Final cost],[P50 (s)],[Gain vs Base],
  ..range(2).map(i=>{
    let g=grad(i)
    let a=g.versus_base.grad1
    let b=g.versus_base.grad1024
    (if i==0 {[A]} else {[B]},rnd(g.diagnostics.grad1.adam_initial_cost,d:3),
     [#rnd(g.diagnostics.grad1.final_min_cost,d:3) → #rnd(g.diagnostics.grad1024.final_min_cost,d:3)],
     [#rnd(a.p50) → #rnd(b.p50)],[#rnd(a.speedup)× → #rnd(b.speedup)×])
  }).flatten())
#cap[*Table 10.* Each arrow goes from scale one to scale 1,024 within the same diagnostic run. Costs are medians. A change in the final minimum can also reflect a different restart decision.]
== What the comparison establishes
Scaling added 12 and 15 net successes relative to the unscaled control. The paired success difference intervals were +5.45 to +19.78 pp and +7.37 to +25.00 pp. Restart counts dropped from 37 to 25 and from 43 to 30. The ratios of total times were approximately 1.09× on both lists. The median of paired time ratios was close to one.

The behavior is consistent with small gradients losing precision. The intervention isolates scaling within this runtime. Device, frameworks and kernels differ between the AMD and NVIDIA systems, so we cannot assign the entire cross-platform gap to one hardware feature. Repeated unscaled runs also differed by one success per list.
#note[*Decision.* The scaled policy solved 68 versus 62 on A and 71 versus 60 on B. Its lower confidence limits against Base were −3.33 and +4.04 pp. A still misses the −3 pp threshold. The diagnostic remains separate from the preselected NVIDIA comparison.]
#pagebreak()
= Interpretation and reproducibility
== Relation to existing planners
#let cite(id,body) = link("https://arxiv.org/abs/" + id, text(fill:teal,body))
The planning objective follows work on visual prediction in feature space. #cite("2411.04983")[Zhou et al. (2024)] optimize actions toward target features with DINO-WM. #cite("2512.24497")[Terver et al. (2025)] study predictor, training and planning choices for joint-embedding world models. Our comparisons hold each model’s weights fixed.

Prior planners use temporal correlations and sample reuse in iCEM #cite("2008.06389")[(Pinneri et al., 2020)], interleave sampling and gradient steps #cite("2004.08763")[(Bharadhwaj et al., 2020)], or refine promising sampled trajectories #cite("2112.07746")[(Huang et al., 2021)]. Here we examine their intersection at short wall-clock budgets. We ask when to stop sampling, how wide to keep the search, and how the decision changes after the selected plan is executed.
== What to reproduce
The public configurations of each task define the frozen assets. The planning harness disables optional decoding and plots. On NVIDIA, the runtime reports PyTorch 2.7.0 with CUDA 12.8. Each shard waits for an idle device, warms the relevant shapes and rotates the order of methods. Interrupted transfer shards resume only after the completed prefix passes a manifest, seed, order and configuration check. The audit requires zero final shard exit codes and exact coverage.

The accompanying archive includes the raw per-episode JSONL files, manifests, code revisions, three deployment configurations, paired comparisons and an offline dashboard. Run the command in the archive README to rebuild the statistics. All main comparisons use episode-weighted metrics. A repeated episode ID in another experiment contributes no additional evidence to the same interval.
== Limits
Both validation lists informed development. The extra width, stress, scaling and feedback experiments followed observations from the earlier runs. A percentile interval in this paper describes a single comparison. It does not account for that adaptive process. Fast closed-loop results also vary across runs. For example, among 48 Reach repeats, 23 terminal outcomes differed for the no-restart policy between the initial experiment and the damping study. Full CEM changed none.

On Reach-Wall, episode 41 had a different rendered goal between the first experiment and the damping study despite identical initial state, seeds and expert return. All methods within each run shared the same goal. Restricting the two studies to 47 matching goal images leaves both without an eligible candidate. The artifact records both digests. We have not isolated the source of the rendering discrepancy.
== Conclusion
On the original Push-T lists, the useful speedup comes from combining correlated exploration and batched refinement. Narrowing helps on JEPA-WM but can remove successful DINO-WM plans. Sampling more broadly also costs memory, and restarts cost more than a median latency suggests. Transfer to feedback control calls for a separate experiment that measures whether a goal is retained until the last step.
