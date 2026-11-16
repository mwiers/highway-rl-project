# Fast-environment experiment

The fast study is separate from the original native-environment pilot. It tests
whether a larger practical training budget produces a useful safety/efficiency
comparison; it does not assume that safety shaping will improve performance.

| Setting | Original pilot | Fast study |
|---|---|---|
| Task | `highway-v0` | `highway-fast-v0` |
| Lanes / surrounding vehicles | 4 / 50 | 3 / 20 |
| Simulation / decision frequency | 15 / 1 Hz | 5 / 1 Hz |
| Episode time limit | 40 s | 30 s |
| Initial ego spacing parameter | 2 | 1.5 |
| Background-to-background collision checks | Enabled | Disabled |
| Default lateral observation normalization range | -16 to 16 m | -12 to 12 m |
| Common high-speed reward weight | 0.4 | 0.8, selected by the development protocol |
| PPO budget | 10,000 requested / 10,240 actual | 30,000 requested / 30,720 actual |
| Training seeds | 0 | 0, 1, 2 |
| Final evaluation episodes per model | 20 | 50, seeds 10000–10049 |

The fast variant changes traffic interactions and numerical integration, so it
is a revised task, rather than an equivalent accelerated simulator. Its initial
traffic desired speeds remain 21–24 m/s, and the ego starts at 25 m/s. PPO uses
the same CPU MLP and SB3 defaults. Observations remain (5, 5), with five actions.
The native kinematic normalizer derives its lateral range from lane count, so
its y-coordinate scaling changes automatically. The observation class/features
are retained; physical TTC/THW calculations do not use normalized observations.
Reward thresholds/weights, safety geometry, 1 Hz post-action measurements, and
deterministic evaluation remain unchanged across the study's three arms.
Relative to the original pilot, training budget and potentially the common
speed reward also change. The study therefore assesses this practical workflow,
not an isolated causal effect of changing the simulator. Only the frozen
within-task M0/M1/M2 comparison isolates the added safety penalties.

## Protocol fixed before final evaluation

1. Train M0 with the default speed weight 0.4 for 30,000 requested steps.
2. Evaluate that pilot on 20 development seeds, 20000–20019. If its mean episode
   speed is at most 20.5 m/s (the minimum-speed behavior seen previously), run
   one separate M0 pilot with speed weight 0.8. Otherwise retain 0.4.
3. Freeze the selected common base reward before evaluating on the final seeds
   or training M1/M2. Train the three arms with seed 0 at the same budget. Reuse
   the matching M0 pilot model, then evaluate it on the final 50 episode seeds.
4. Repeat the frozen comparison with training seeds 1 and 2. Report individual
   seed results as well as equally weighted means across the three seeds.

This pilot selection depends only on M0 development performance. Final test
episodes are not used to tune weights. A 0.8 choice would make M0 a modified
baseline, and all three arms would share that modification. No additional
weight search, algorithm change, or budget extension is part of this protocol.

Models and per-episode CSVs are retained under `results/fast_study/default/` or
`results/fast_study/speed08/`. `results/fast_study/study.json` records selection,
stage, model paths, and final evaluation paths; `selected_config.yaml` records
the frozen configuration. Original `results/native_ppo/models`, `results/native_ppo/training`, and
`results/native_ppo/evaluation` are preserved. Comparison rejects mismatched tasks, common
base rewards, PPO settings, budgets, thresholds, or evaluation seeds.

Action counts supplement actual lane transitions. Plots show training-seed
standard deviations and individual seed values, rather than claiming that
episodes sharing traffic seeds across models are independent replications.
TTC minima are interpreted alongside collision rate, exposure, coverage, and
THW: large TTC values from tiny closing speeds can dominate their mean.

## Running the workflow

From `highway-rl/`, using the installed environment:

```powershell
.\.venv\Scripts\python.exe -u scripts/run_fast_study.py
```

Completed models and matching evaluations are reused if the script is restarted.
To compare all three training seeds after completion:

```powershell
.\.venv\Scripts\python.exe -m highway_rl.plots --config configs/fast.yaml --seeds 0 1 2
```

## Findings

The default-reward M0 pilot completed 30,720 steps in approximately 15.2 minutes.
On its 20 development episodes it averaged 20.004 m/s, selected `SLOWER` on every
action, made no lane changes, and collided once (5%). Low-THW exposure averaged
43%. The recorded selection rule therefore triggered the separate pilot with
speed weight 0.8. Faster simulation alone did not remove minimum-speed behavior.

The 0.8 pilot also averaged 20.004 m/s on the same development seeds. The common
speed weight was frozen at 0.8 according to the protocol, but this adjustment
did not eliminate the seed-0 minimum-speed behavior. M0 in the final comparison
is therefore a **modified baseline**, not the original native reward. This
choice was fixed before the final nine-model comparison below.

All nine final models completed the fixed budget, followed by 50 deterministic
evaluation episodes each. The three training seeds gave identical episode
metrics within and across reward arms:

| Reward | Collision rate | Mean speed (m/s) | Mean low-TTC exposure | Mean low-THW exposure | Mean duration (s) | Lane changes/episode |
|---|---:|---:|---:|---:|---:|---:|
| M0 | 4% | 20.015 | 0.585% | 51.667% | 29.8 | 0 |
| M1 | 4% | 20.015 | 0.585% | 51.667% | 29.8 | 0 |
| M2 | 4% | 20.015 | 0.585% | 51.667% | 29.8 | 0 |

Every final model selected `SLOWER` on every evaluated action (1,490 actions per
model), with no `FASTER` or lane-change commands. All nine actor weight sets are
distinct, and all have fifteen completed PPO rollout/update cycles. Identical
behavior therefore reflects the learned deterministic action choices, rather
than duplicate model files or an incomplete training run.

The collisions occurred on seeds 10028 and 10041 for every model. Diagnostic
replays matched the saved episode measurements and showed forward contacts
after the leading vehicle slowed below the ego's minimum 20 m/s target speed.
TTC/THW were effectively zero at contact. The first 20 final seeds had no
collisions; the additional 30 seeds exposed these two cases. This does not
establish how the original task would perform on those additional seeds.

TTC was applicable in 37 of 50 episodes; the other 13 remain blank for minimum
TTC and low-TTC exposure. THW was applicable in every episode. Summaries average
defined episode values and give equal weight to training seeds. These are 450
model-episode evaluations on **50 shared traffic seeds**, rather than 450
independent initial traffic scenes. Seed standard deviations of zero describe
the observed identical policies; they do not establish population certainty.

Final models took approximately 14.2–15.0 minutes each. Recorded training time
was approximately 147 minutes including the additional default-reward pilot, at
34.83 decisions/second versus 3.41 in the original runs: **10.22 times the
training throughput**. Training plus evaluations/plots took about 2 hours
35 minutes from the start of the first pilot. All study models trained
sequentially on CPU. The original native model hashes are unchanged.

The numerical audit checked all nine configurations, PPO update counts, episode
rows, action totals, applicability/blank-value handling, and summary arithmetic.
The 13 numerical/compatibility/smoke checks passed, and completed-result caching
was verified without allowing new training or evaluation. Final three-seed
figures were inspected. The exact per-model summary and aggregate are:

- `results/fast_study/speed08/evaluation/summary_seed0-1-2_20261114T024413018314Z.csv`
- `results/fast_study/speed08/evaluation/aggregate_seed0-1-2_20261114T024413018314Z.csv`

The three final figures have the matching `seed0-1-2_20261114T024413018314Z` tag
under `results/fast_study/speed08/figures/`. `study.json` links every source model
and episode CSV and records the audit and timing results.

## Decision

The fast task is a practical platform for further bounded pilots: it delivers
substantially more training and replication in the available time. This tested
30,000-step/default-PPO/0.8-speed-weight setup **does not produce the intended
high-speed safety/efficiency comparison**. The baseline retains its minimum
speed strategy, and the added TTC/THW penalties produce no observed behavioral
benefit on the final episodes. The 0.8 choice is a protocol choice, not a
validated optimal reward weight.

Keep the fast task available for iteration, but assess baseline learning and
the common reward objective before another full three-arm grid. These results
do not distinguish insufficient learning from a persistent conservative reward
preference, and do not establish that safety shaping is ineffective generally.
The fast variant's lower integration frequency, changed observation scaling,
traffic setup, and simplified background collisions also limit generalization
to the original task.
