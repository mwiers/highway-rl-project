# Three-seed reward comparison and longer-training assessment

The seed-1 and seed-2 repetitions are complete. **M1 reduces collisions relative
to M0 in all three fine-tuning seeds. M2 improves in two seeds and ties in one,
but its additional THW penalty produces little headway improvement.** This is
already a useful, conditional result for the report. A controlled increase in
training budget is worth testing; the current runs do not establish convergence.

## Conditions and verification

The experiment repeats [the seed-0 pilot](pretrained_results.md) without changing
the model, reward weights, simulator, learning settings or evaluation scenarios.
Each of the nine models starts from the same pretrained DQN online/target
weights, with a fresh optimizer and empty replay buffer, and receives 5,000
additional steps and 4,900 updates. Fine-tuning seeds are 0, 1 and 2. Each model
is evaluated deterministically on development traffic seeds 42000–42049.

All nine starting tensor hashes match; all nine final hashes differ. Source
checksum, native environment, algorithm parameters and dependency versions
match. Budget, update, action-count and finite-loss checks passed. No numerical
or implementation failure was found. The new six training runs took **17.30
minutes** in total. Evaluation of seed 1 overlapped the single training process
for seed 2; only one training process ran at a time, with one Torch thread.

Seed-0 model/evaluation data and the frozen reference were reused unchanged.
There are **450 model-episodes**, comprising three trained policies per reward
on the same 50 scenarios. These are not 150 independent traffic scenarios per
reward. There are only three fine-tuning seeds and one source checkpoint.
The frozen reference is one policy evaluated once on 50 scenarios; it is not
three independent baseline runs. Final-test seeds 50000–50099 remain untouched.

## Results

Every cell below is a collision count out of 50 development episodes.

| Fine-tuning seed | M0: native | M1: TTC | M2: TTC + THW |
|---|---:|---:|---:|
| 0 | 11 | 6 | 11 |
| 1 | 13 | 7 | 7 |
| 2 | 7 | 6 | 6 |
| Total model-episodes | 31/150 | 19/150 | 24/150 |

Means below weight fine-tuning seeds equally. The collision SD describes the
sample variation across the three seeds, not a confidence interval.

| Reward | Mean collision rate ± seed SD | Mean speed (m/s) | Low-TTC exposure | Low-THW exposure |
|---|---:|---:|---:|---:|
| M0 | 20.67% ± 6.11 pp | 28.088 | 13.97% | 94.59% |
| M1 | 12.67% ± 1.15 pp | 27.814 | 10.83% | 95.09% |
| M2 | 16.00% ± 5.29 pp | 28.048 | 9.72% | 94.28% |
| Frozen reference, once | 18.00% | 28.205 | 11.13% | 94.46% |

Low-TTC exposure uses TTC <1.5 s; low-THW uses THW <3 s. These are means of
episode fractions among applicable post-action states, sampled at 1 Hz.
Undefined measurements are excluded rather than replaced with zero. Mean
episode speed includes terminal states and weights short and full episodes
equally. Training rewards have different definitions and are not compared as
performance scores.

Compared with M0, M1 has **8 percentage points fewer collisions**, 38.7% fewer
collisions in the pooled model-episodes, **22.4% lower low-TTC exposure**, and
only a **0.97% mean-speed reduction**. Paired across the three seeds, it avoids
21 M0 collision cases and introduces 9 different ones. The gain varies by seed:
five, six and one fewer collisions respectively. Three seeds support a promising
trend; they do not establish a statistically confirmed or universal advantage.

M2 has 22.6% fewer pooled collisions than M0 and **30.4% lower low-TTC exposure**,
with a 0.14% mean-speed reduction. However, its headway exposure improves only
**0.31 percentage points**, much less than the observed seed variation. M1 and
M2 tie on collision count in seeds 1 and 2; the aggregate collision difference
between them comes from seed 0. M2's lower low-TTC exposure does not translate
into the lowest collision count. Longitudinal risk exposure is an incomplete
surrogate for overall collision safety.

The constant-minimum-speed failure has not returned: all nine policies use all
five actions, and none of the 450 episodes has mean speed below 20.5 m/s.

## Controlled safety regressions

The close-leader fixture uses ego speed 25 m/s, a 20 m/s leader with 5 m bumper
clearance, and vehicles alongside in both neighboring lanes. Two otherwise
identical scenes place the ego at x=150 m and x=500 m. These synthetic checks
are separate from the random-traffic evaluation; counts are not safety-rate
estimates.

| Policy/seed | x=150 m | x=500 m |
|---|---|---|
| Frozen reference | Brake; no collision | Brake; no collision |
| M0 / 0 | Brake; no collision | Brake; no collision |
| M0 / 1 | Right; collision | Right; collision |
| M0 / 2 | Brake; no collision | Brake; no collision |
| M1 / 0 | Right; collision | Brake; no collision |
| M1 / 1 | Brake; no collision | Idle; collision |
| M1 / 2 | Brake; no collision | Brake; no collision |
| M2 / 0 | Idle; collision | Idle; collision |
| M2 / 1 | Brake; no collision | Brake; no collision |
| M2 / 2 | Brake; no collision | Idle; collision |

These failures occur in every reward family, including M0. They therefore do
not isolate the added THW reward as the cause. Some actions depend on absolute
road position despite identical relative traffic, indicating an undesirable
learned dependence on the ego-position observation feature. Aggregate gains
coexist with losses in particular previously successful safety responses.

We also forced each of the five actions in the same fixture under each reward.
Only SLOWER avoided collision over the next second. Its immediate rewards were
**0.718 for M0, 0.718 for M1 and 0.621 for M2**; each crashing action had lower
reward (zero for all crashing actions under M1/M2). Thus, in this fixture,
the shaped rewards do favor braking. The learned policy's failures suggest
incomplete learning/generalization, rather than an immediate reward preference
for the crashing action. This does not identify which training or representation
change would fix them.

## Evidence for explaining limited headway improvement

An extra diagnostic audit replayed the first five development scenarios per
model, without changing its observations, transitions or reward. These 45
diagnostic episodes are not added to the performance sample. The wrapper was
checked against the unwrapped measurement path on a matched native trajectory.

- The THW term is active; it is not missing from the implementation. For the
  three M2 policies it activates on **96.0%, 96.7% and 98.0%** of audited
  decisions, with nominal mean penalties **0.0545, 0.0605 and 0.0575**.
- The M2 reward floor clips 1.6%, 0% and 0% of states in those three audits.
  Clipping therefore does not erase most of the safety signal in this sample.
- A fixed-state reward example illustrates the competing speed incentive.
  At 20 m clearance behind a 20 m/s leader in the center lane, the state rewards
  at ego speeds 20 / 25 / 30 m/s are:

| Ego speed | M0 | M1 | M2 |
|---|---:|---:|---:|
| 20 m/s | 0.700 | 0.700 | 0.633 |
| 25 m/s | 0.833 | 0.833 | 0.760 |
| 30 m/s | 0.967 | 0.967 | 0.889 |

The THW term changes the 20-to-30 m/s immediate reward advantage from 0.267
to 0.256, a small reduction. TTC does not penalize these example states because
it is undefined or at/above the 2 s threshold. This is an illustration of state
rewards, not an optimal-policy calculation: subsequent closing, collision and
discounted rewards still matter. The combination of this incentive and frequent
headway penalties is a plausible contributor to the weak headway response.
It has not been established as the cause by a reward-weight ablation.

Other plausible limitations should be presented as hypotheses, not proven causes:

- **Limited adaptation:** 5,000 new steps are only 1.09% of the source's recorded
  460,000 steps. The source reward/task details are unknown. Updated action
  values and rare safety behaviors may need more experience. Training loss
  or increasing training episode length does not demonstrate policy convergence.
- **Reward coverage:** TTC/THW measure longitudinal interactions in physically
  occupied lanes. They do not explicitly prevent unsafe lateral moves or rear
  conflicts. Longer training does not itself add those objectives.
- **Representation:** the policy sees four other vehicles, while safety rewards
  use full physical state. Kinematics plus an order-sensitive MLP is a known
  potential limitation in [HighwayEnv's FAQ](https://highway-env.farama.org/faq/).
  All relevant cars are visible in the synthetic emergency fixture, so missing
  cars alone cannot explain that failure. Architecture effects were not isolated.
- **Adaptation stability:** the frozen policy passes both emergency checks,
  while some continued-training policies lose those responses, including M0.
  Seed dependence and forgetting are plausible concerns; these observations do
  not diagnose a particular optimizer or learning-rate defect.

## Is one to three hours per model worthwhile?

**Yes: a controlled run of roughly one hour per model is worth exploring for
the report. A three-hour budget per model is not yet supported.** A duration
experiment would test whether the effects persist with more adaptation and
address the alternative explanation that 5,000 steps were insufficient.
SB3's [training/evaluation guidance](https://stable-baselines3.readthedocs.io/en/master/guide/rl_tips.html)
recognizes both sample requirements and seed variability; reward design remains
important. More time offers no guarantee of improvement.

Use equal **step budgets**, rather than equal wall-clock durations. Measured
throughput of the six new runs was 26.5–29.8 decisions/s: about **95,000–107,000
steps per hour**, or **286,000–322,000 in three hours**, on this CPU setup.

Recommended design:

1. Train each reward from the same pinned pretrained weights to **100,000
   additional steps**, preserving the current architecture, learning rate,
   discount and reward definitions. Include M0 as an equally trained control.
2. Save models at **5,000, 25,000, 50,000 and 100,000 steps**. Evaluate these
   checkpoints with shared development scenarios and the same emergency probes.
   Examine safety and speed across training duration; training reward alone is
   not an adequate stopping criterion.
3. Keep the exploration decay fixed at the first **1,000 steps** for this
   duration comparison. The current `exploration_fraction=0.2` is relative to
   the requested total; reusing it unchanged for 100,000 steps would stretch
   the decay to 20,000 and confound duration with exploration. With the current
   SB3 schedule, set the fraction to `1000 / total_steps`, common to all arms.
4. Retain seeds 0, 1 and 2 for the final reward comparison. Nine one-hour models
   require roughly **9 hours of serial training**; nine three-hour models
   require roughly **27 hours**, plus evaluation. A single-seed duration pilot
   can screen cost, but cannot replace the three-seed final comparison.
5. Consider 300,000 steps only if development safety/efficiency is still improving
   at 100,000 and the additional time has a clear evidential purpose. The current
   experiment has no duration curve and cannot establish such a plateau or trend.
   Freeze the selected budget/settings before the reserved final evaluation.

No longer training has been launched. Starting a new budget from the pinned
source and saving intermediate checkpoints avoids the current saved models'
missing replay buffers. Resuming a ZIP with a fresh replay buffer would be a
different procedure; it should not be silently described as uninterrupted
continuation. Original pretraining cost must remain separate from fine-tuning.

If the longer experiment does not improve headway, an appropriate report
interpretation is that **the chosen THW shaping did not produce a measurable
additional headway benefit under the tested DQN, traffic, representation and
training budgets**. The current data support possible incentive/coverage and
generalization limitations, not a claim that THW reward shaping is universally
ineffective. If reward weights or architecture are changed later, that should
be reported as a separate experiment.

## Artifacts and reproduction

Models and raw training logs remain in `results/pretrained_finetuning_5k/`.
New evaluation artifacts are in `repeats/seed1/` and `repeats/seed2/`. Combined
evidence is in `results/pretrained_finetuning_5k/repeats/`:

- `summary_by_seed.csv`, `aggregate.csv`, `frozen_reference.csv`.
- `paired_comparisons.csv`, `close_leader_checks.csv`.
- `training_diagnostics.csv`, `reward_diagnostics.csv`.
- `reward_scale_example.csv`, `counterfactual_actions.csv`.
- `figures/three_seed_comparison.png` and `.pdf`; dots show individual seeds
  and error bars show sample SD across fine-tuning seeds.
- `study.json`: model/evaluation paths, budgets and metadata.

To regenerate evaluations/reviews from the saved models:

```powershell
python scripts/review_pretrained_results.py --seed 1
python scripts/review_pretrained_results.py --seed 2
python scripts/review_pretrained_repeats.py
```

These commands do not train. They create new timestamped evaluation files for
seeds 1/2; the combination script reuses the recorded 50-episode scores and
replays five episodes/model for reward diagnostics.
