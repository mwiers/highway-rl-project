# 5k fine-tuning: three-seed confirmation

## Purpose

Repeat the seed-0 pilot with training seeds 1 and 2, holding initialization,
budget, learning settings, task and development cases fixed. All nine policies
had the same initial tensor hash and distinct final hashes. Conditions are in
[the folder guide](../README.md).

## Results

Collision counts out of the same 50 development scenarios per model:

| Training seed | M0 | M1 | M2 |
|---|---:|---:|---:|
| 0 | 11 | 6 | 11 |
| 1 | 13 | 7 | 7 |
| 2 | 7 | 6 | 6 |

| Reward | Mean collision rate | Mean speed | Low-TTC exposure | Low-THW exposure |
|---|---:|---:|---:|---:|
| M0 | 20.67% | 28.088 m/s | 13.97% | 94.59% |
| M1 | 12.67% | 27.814 m/s | 10.83% | 95.09% |
| M2 | 16.00% | 28.048 m/s | 9.72% | 94.28% |

M1 improved collision counts in all three seeds with about 0.97% lower speed.
M2 improved two and tied one, but its extra THW penalty gave little headway
benefit. There were 450 model-episodes on 50 shared scenarios, not 150 independent
traffic cases per reward. The frozen reference was evaluated once.

## Safety diagnostics and decision

At 5k, M0/M1/M2 failed 2/6, 2/6 and 3/6 controlled emergency checks, while the
frozen reference passed both of its fixtures. Forced-action checks found only
SLOWER avoided the one-second collision; the shaped immediate reward did not
prefer the crashing actions. Reward audits showed active penalties. The cause
of learned response regressions remained unresolved.

The observed separation supported a fixed longer-budget study. It did not
establish convergence or a universal reward advantage. Reward weights were
retained, and test scenarios 50000-50099 stayed reserved until the final study.

[Combined aggregate](../results/repeats/aggregate.csv),
[per-seed summary](../results/repeats/summary_by_seed.csv),
[reward diagnostics](../results/repeats/reward_diagnostics.csv) and
[manifest](../results/repeats/study.json) contain the supporting artifacts.
