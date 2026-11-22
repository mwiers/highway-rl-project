# Study context and seven-step methodology

## Context

This ENGR 501 project asks whether TTC and THW penalties improve learned highway
driving safety while retaining efficiency. The initial PPO comparison collapsed
to minimum-speed driving, so development focused on obtaining a useful baseline
within a practical training time. The final experiment fine-tunes one fixed
public DQN in the native fast task. Algorithm and environment changes belong to
development; the final reward comparison holds them fixed.

## Problem-solving sequence

| Step | Purpose | Detailed record |
|---|---|---|
| 1. Native PPO comparison | Establish the initial M0/M1/M2 implementation and baseline behavior | [01 Native PPO](../experiments/01_native_ppo/README.md) |
| 2. Fast-task and speed-incentive study | Reduce runtime and test whether more training/stronger speed reward resolves the strategy | [02 Fast PPO](../experiments/02_fast_ppo/README.md) |
| 3. Targeted behavior diagnostics | Separate acceleration learning from traffic behavior; screen bounded PPO setting changes | [03 Behavior pilots](../experiments/03_behavior_pilots/README.md) |
| 4. Pretrained baseline validation | Find a usable traffic-responsive initialization and check compatibility/provenance | [04 Pretrained baseline](../experiments/04_pretrained_baseline/README.md) |
| 5. Short fine-tuning pilot | Test equal-budget reward adaptation from identical pretrained weights | [05 Seed-0 pilot](../experiments/05_pretrained_finetuning_5k/docs/pretrained_results.md) |
| 6. Repeat across seeds | Check whether the pilot separation survives training randomness before extending the budget | [05 Seed repetitions](../experiments/05_pretrained_finetuning_5k/docs/pretrained_repeats.md) |
| 7. Fixed 100k study and reserved test | Assess late-stage stability, compare final policies out of sample and audit behavioral regressions | [06 Final study](../experiments/06_pretrained_finetuning_100k/README.md) |

Steps 1-6 are exploratory development. Step 7 is the report's formal reward
comparison. The 5k pilot and repetitions share one folder to keep their common
models, configuration and evidence together.

## Brief step-7 results

Three training seeds, 100 shared reserved traffic cases per model:

| Reward | Mean collision rate | Mean speed |
|---|---:|---:|
| M0: native | 9.67% | 28.777 m/s |
| M1: TTC | 7.33% | 28.782 m/s |
| M2: TTC + THW | 11.00% | 28.644 m/s |

M1 had fewer collisions in every seed with essentially unchanged speed. M2
lowered TTC/THW exposure but increased collisions. Only M2 met every per-seed
practical plateau tolerance; a plateau did not imply the best collision result.
Minimum-speed collapse was absent, while controlled emergency responses regressed.

These findings support a bounded course-project conclusion. Three fine-tuning
seeds from one checkpoint and 100 shared traffic cases do not establish universal
superiority, statistical significance or robust safety. The
[final results report](../experiments/06_pretrained_finetuning_100k/results/report.md)
contains the full comparison, diagnostics and limitations; study-specific details
remain in the linked experiment folders.
