# MetaWorld initialization sweep

Keep the FP32 no-guidance hybrid, official final-state success, seven calls per episode and the original horizon. Change only proposal initialization. The reference has zero starting mean and unit scale. Warm starts shift the previous optimized action by the executed prefix. The existing planner uses half the specified scale for the retained prefix, skips the early elite gate on warm calls, and starts each episode cold. This tests that bundled behavior.

| Profile | Reuse | Initial scale | Retained prefix scale |
|---|---|---:|---:|
| warm100 | yes | 1.0 | 0.50 |
| cold70 | no | 0.7 | — |
| warm70 | yes | 0.7 | 0.35 |
| warm50 | yes | 0.5 | 0.25 |

Run from the worktree root with the shared models, datasets, and fp32-no-guide-v1 reference records available.

```bash
bash research/liumq3090/sweep.sh
```

Eight jobs cover the first 12 episodes of Reach DINO-WM and Reach-Wall JEPA-WM. Compare each profile to the same episode indices of the reference. Require more total successes and a geometric mean P50 ratio (profile/reference) at most 1.05. Rank by net successes then lower latency ratio. Only a qualifying profile proceeds to all four settings with 48 episodes each. The report excludes the 24 tuning cases in a second breakdown. Other evaluation cases have been inspected in earlier work, so this is exploratory validation.

```bash
root=/data3/zhangrongzhou/world-model/liumq3090/mw-sweep-v1
python research/liumq3090/select_profile.py "$root" --preview --report
```

Each profile uses an exclusive card with renderer affinity. Times include observation encoding, planning and CPU action return. The first warmup call is excluded. Report success from completed episodes only. Do not merge screening results into the original comparison.

## Recorded results

Cold70 succeeded in 58/192 episodes versus 57/192 for the reference, with unchanged geometric mean planning latency at reported precision. The small net difference masks 39 gains and 38 losses. These exploratory results do not establish a consistent improvement.


Times in seconds per call. Reference uses scale 1 without warm start.

### Screen

| Profile | Setting | Reference | Profile wins | Ref P50 | P50 | P95 | Gained | Lost |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| warm100 | reach_dino-wm | 3/12 | 3/12 | 9.68 | 9.85 | 9.91 | 3 | 3 |
| warm100 | reach-wall_jepa-wm | 3/12 | 3/12 | 6.67 | 6.76 | 7.74 | 3 | 3 |
| cold70 | reach_dino-wm | 3/12 | 5/12 | 9.68 | 9.61 | 9.65 | 3 | 1 |
| cold70 | reach-wall_jepa-wm | 3/12 | 3/12 | 6.67 | 6.75 | 7.77 | 3 | 3 |
| warm70 | reach_dino-wm | 3/12 | 3/12 | 9.68 | 9.66 | 9.73 | 3 | 3 |
| warm70 | reach-wall_jepa-wm | 3/12 | 0/12 | 6.67 | 6.72 | 7.74 | 0 | 3 |
| warm50 | reach_dino-wm | 3/12 | 3/12 | 9.68 | 9.94 | 10.06 | 1 | 1 |
| warm50 | reach-wall_jepa-wm | 3/12 | 3/12 | 6.67 | 6.77 | 6.96 | 3 | 3 |

Selection status: cold70.

### All episodes

| Profile | Setting | Reference | Profile wins | Ref P50 | P50 | P95 | Gained | Lost |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| cold70 | reach_dino-wm | 12/48 | 18/48 | 9.69 | 9.85 | 9.89 | 13 | 7 |
| cold70 | reach-wall_jepa-wm | 6/48 | 11/48 | 6.70 | 6.75 | 7.84 | 9 | 4 |
| cold70 | reach_jepa-wm | 22/48 | 13/48 | 6.84 | 6.69 | 6.73 | 9 | 18 |
| cold70 | reach-wall_dino-wm | 17/48 | 16/48 | 9.68 | 9.67 | 9.72 | 8 | 9 |

Net wins +1 over 192 episodes. Geometric mean P50 ratio 1.0000.

### Excluding 24 screening episodes

| Profile | Setting | Reference | Profile wins | Ref P50 | P50 | P95 | Gained | Lost |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| cold70 | reach_dino-wm | 9/36 | 16/36 | 9.70 | 9.85 | 9.89 | 13 | 6 |
| cold70 | reach-wall_jepa-wm | 3/36 | 8/36 | 6.70 | 6.75 | 7.83 | 6 | 1 |
| cold70 | reach_jepa-wm | 22/48 | 13/48 | 6.84 | 6.69 | 6.73 | 9 | 18 |
| cold70 | reach-wall_dino-wm | 17/48 | 16/48 | 9.68 | 9.67 | 9.72 | 8 | 9 |

Net wins +2 over 168 episodes. Geometric mean P50 ratio 0.9997.
