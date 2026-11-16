# Pretrained DQN reward fine-tuning: seed-0 pilot

The repetitions for seeds 1 and 2 are now complete. See
[the three-seed results and duration assessment](pretrained_repeats.md).
The numbers below describe the original seed-0 pilot.

M1 provides the most promising safety/efficiency tradeoff in this development
pilot. It has five fewer collisions than the equally fine-tuned M0, with a
2.75% mean-speed reduction. M2 does not improve collision count over M0 and
barely changes headway exposure. Controlled checks reveal safety regressions
that prevent treating any fine-tuned policy as robustly validated.

## Run conditions

- Shared public DQN checkpoint: 460,000 recorded pretraining steps; source and
  limitations are documented in [pretrained_baseline.md](pretrained_baseline.md).
- M0/M1/M2 each received **5,000 additional steps**, **4,900 gradient updates**,
  and fine-tuning seed **0**, starting from identical online/target tensors.
- Empty replay buffers and fresh optimizers for each arm; CPU, one Torch thread.
- Native `highway-fast-v0`, HighwayEnv 1.12.1: three lanes, 20 surrounding
  vehicles, 5 Hz physics, 1 Hz policy, 30-second episodes, (5,5) kinematics,
  five discrete actions. Native speed-reward weight 0.4 is common to all arms.
- Learning rate 0.0001; discount 0.9; batch 64; original 256x256 architecture;
  first 100 transitions use random replay warmup; epsilon 0.1 to 0.03 over
  the first 1,000 steps. Complete settings: `configs/pretrained.yaml`.
- M1 subtracts the existing TTC penalty, weight 0.25 and threshold 2 s. M2
  also subtracts the THW penalty, weight 0.10 and threshold 3 s. Reward floor 0.
- All four policies, including the unchanged frozen reference, were evaluated
  deterministically on **50 shared development seeds, 42000–42049**.
- Training took **8.58 minutes** total (M0 168.7 s, M1 172.7 s, M2 173.2 s).
  Training plus the 200 evaluation episodes took approximately 12 minutes.
  No experimental settings were changed during the run.

## Results

| Policy | Collisions | Mean speed (m/s) | Low-TTC exposure | Low-THW exposure | Mean lane changes |
|---|---:|---:|---:|---:|---:|
| Frozen reference | 9/50 (18%) | 28.205 | 11.13% | 94.46% | 7.94 |
| M0: native reward | 11/50 (22%) | 28.221 | 16.13% | 95.20% | 6.32 |
| M1: TTC | 6/50 (12%) | 27.446 | 9.46% | 95.67% | 6.52 |
| M2: TTC + THW | 11/50 (22%) | 28.345 | 10.47% | 94.44% | 7.58 |

Exposure is the mean of per-episode fractions among applicable post-action
states, at 1 Hz: TTC <1.5 s, THW <3 s. It is not a percentage of all physics
frames. Undefined TTC/THW remain undefined. Mean speeds include terminal states
and weight episodes equally, including episodes shortened by collisions.

M1 reduces low-TTC exposure by **6.67 percentage points**, or **41.4% relative
to M0**, while speed decreases by **0.775 m/s (2.75%)**. Mean episode duration
rises from 27.00 to 28.34 s. Its mean episode-minimum TTC is 1.032 s versus
0.774 s for M0. Its low-THW exposure remains high and slightly increases.

Paired collision outcomes give more context than totals alone:

| Comparison | Reference collisions avoided | New collisions introduced |
|---|---:|---:|
| M1 versus M0 | 7 | 2 |
| M2 versus M0 | 6 | 6 |
| M1 versus frozen | 5 | 2 |
| M0 versus frozen | 5 | 7 |
| M2 versus frozen | 4 | 6 |

M0's extra native-reward training does not improve the frozen reference on
this set. M2's THW exposure improves only 0.75 percentage points over M0 and
is essentially unchanged from the frozen reference. The added THW penalty
therefore has not produced a useful headway benefit in this pilot.

## Behavioral checks and unusual patterns

The constant minimum-speed failure has **not** returned. Every policy uses
all five actions, and no evaluated episode has mean speed below 20.5 m/s.
M0/M1/M2 choose SLOWER on 11.85% / 19.83% / 9.05% of decisions, rather than
100%. Their lane changes and action distributions are distinct.

The native-observation probes nevertheless expose lost safety responses.
For the four matched free/close-leader pairs at x=150/500 m and ego speed
25/30 m/s, the frozen model and M0 pass 4/4, M1 passes 3/4, and M2 passes 2/4.
Passing means choosing a different action from SLOWER in free flow and
choosing SLOWER with a close leader and occupied neighboring lanes. This is
a narrow diagnostic, not a complete safety test.

We also stepped a specific fixture for one second: ego 25 m/s, leader 20 m/s,
5 m bumper clearance, both neighboring lanes occupied by parallel 25 m/s
vehicles. All use the same physical setup and native fast-task collision rules.

| Policy | Ego x=150 m | Ego x=500 m |
|---|---|---|
| Frozen | SLOWER; no collision | SLOWER; no collision |
| M0 | SLOWER; no collision | SLOWER; no collision |
| M1 | RIGHT; collision | SLOWER; no collision |
| M2 | IDLE; collision | IDLE; collision |

These eight synthetic checks are separate from the 50 random-traffic episodes.
M1's action changes when only absolute road position changes, despite identical
relative traffic. M2 loses the source policy's braking response at 25 m/s in
both positions. Aggregate collision improvement alone would miss these failures.
TTC/THW shaping does not guarantee protection against lateral collisions.

Additional cautions:

- All policies still spend roughly 94–96% of applicable states below 3 s THW.
  The extra headway term has not corrected close following.
- Lane-changing remains frequent. Counts alone cannot distinguish passing
  from unnecessary switching; no claim of smoother driving is supported.
- The frozen model's earlier 4/50 collisions were on seeds 41000–41049.
  Its 9/50 here occurs with identical frozen weights on different seeds.
  Comparisons across those seed sets would be misleading.
- This is one fine-tuning seed and one source checkpoint. These results are
  preliminary; they do not establish a repeatable or statistically confirmed
  advantage. A larger penalty is not supported as the immediate solution.

Recommended next experiment: repeat the same three-arm, 5,000-step pilot for
fine-tuning seeds 1 and 2, retaining the shared evaluation seeds and controlled
checks. Keep the frozen checkpoint as a reference. If the braking regressions
repeat, investigate a smaller learning rate as a separate controlled change
before increasing training duration or adjusting reward weights. Final-test
seeds 50000–50099 remain untouched.

## Saved evidence

All artifacts are under `results/pretrained_finetuning_5k/`:

- `models/`: saved M0/M1/M2 ZIPs and complete metadata JSONs.
- `training/`: Monitor episode logs and SB3 learning statistics.
- `evaluation/`: 50 episode rows per policy, evaluation metadata and standard comparisons.
- `summary.csv`, `paired_comparisons.csv`, `close_leader_check.csv`.
- `probes/`: 54 native physical-state probes per policy, with all five Q-values.
- `figures/pretrained_pilot.png` and `.pdf`: four-policy comparison; standard
  collision, speed and training-reward figures are also saved.
- `study.json`: exact paths, hashes, settings, verification and interpretation.

Checks confirmed identical starting tensors, simulator settings, algorithm
parameters and package versions; fresh replay/optimizer state; three distinct
final tensor hashes; exact budgets/update counts; finite logged losses;
correct shared evaluation seeds and complete action counts. The standard
comparison's fairness checks passed. No implementation failure was identified.

`scripts/review_pretrained_results.py` reproduces the evaluation, probes,
controlled checks, summaries and plots from the saved models; it does not train.
It creates new timestamped episode evaluations when run again.
