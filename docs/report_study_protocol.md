# Frozen protocol: 100,000-step report experiment

This is the report's final reward comparison, separate from the 5,000-step
development pilots. The user authorized its execution on 15 November 2026.
The protocol/configuration and training source are captured before launch in
`results/pretrained_finetuning_100k/provenance/` and `protocol.json`.

| Item | Fixed selection |
|---|---|
| Algorithm | Stable-Baselines3 DQN, 256x256 ReLU MLP, CPU |
| Initialization | Same pinned public checkpoint, recorded pretraining 460,000 steps |
| Fine-tuning seeds | 0, 1, 2 |
| Additional budget | 100,000 environment decisions per reward/seed: 9 models total |
| Environment | Native `highway-fast-v0`, HighwayEnv 1.12.1 |
| Traffic/timing | 3 lanes, 20 NPCs, 5 Hz physics, 1 Hz policy, 30 s episodes |
| Observations/actions | Native 5x5 kinematics; five discrete actions |
| Base reward | Native reward; speed weight 0.4 |
| M0 | Base reward |
| M1 | Base minus bounded TTC penalty, threshold 2 s, weight 0.25, floor 0 |
| M2 | M1 plus bounded THW penalty, threshold 3 s, weight 0.10, floor 0 |
| Discount / learning rate | 0.9 / constant 0.0001 |
| Replay / batch | Fresh replay, capacity 100,000; batch 64; 100-step random warmup |
| Updates / target | One gradient update per step after warmup; target interval 1,000 |
| Exploration | 0.10 to 0.03 over the first 1,000 steps; thereafter 0.03 |
| Optimizer | Fresh optimizer, common to all arms |
| Checkpoints | 5k, 25k, 50k, 75k, 100k additional steps |
| Development evaluation | 50 shared seeds: 42000–42049, each checkpoint |
| Primary test evaluation | 100 shared reserved seeds: 50000–50099, final 100k models only |
| Determinism in evaluation | Greedy actions; fixed traffic seeds |
| Reference | Frozen source policy, evaluated once on each scenario set |

The 75k checkpoint supplements the previously proposed checkpoints to provide
three late observations for assessing stability. Only the final 100k models
enter the primary comparison; no checkpoint is selected using test results.
The reserved set has not been used in this project's development work. The
publisher's original training/evaluation scenarios are unknown.

The exploration fraction is 0.01 of 100,000, preserving the pilot's absolute
1,000-step decay. Training reward definitions differ and their levels are not
cross-model performance measures. Evaluation uses collision occurrence, mean
episode speed, minimum TTC/THW, conditional low-risk exposures, duration and
physical lane changes, with the existing bumper-clearance safety definitions.
Low-TTC/THW thresholds remain 1.5 s / 3 s. Undefined measurements remain blank.

## Convergence assessment

One hundred thousand steps is a fixed budget, not proof of convergence. Plot
development metrics at all checkpoints with individual seed values and seed SD.
Describe late behavior at 50k, 75k and 100k. Predeclared engineering tolerances
for a descriptive aggregate plateau are ranges no greater than:

- collision rate: 4 percentage points;
- mean speed: 0.5 m/s;
- low-TTC and low-THW exposure: 3 percentage points each.

These tolerances do not establish statistical convergence. Inspect per-seed
changes too; stable averages can mask unstable individual policies. Report
continued improvement, regression or oscillation if present. The training
budget and reward weights will not be changed after seeing development trends.
Do not infer convergence from the TD loss or training return alone.

## Checkpoint and execution integrity

All learning is performed by ordinary SB3 DQN. A small observation hook calls
the unchanged `DQN.train` and saves only after its gradient update and counter
complete. A verification test confirms identical final online/target tensors
to unmodified DQN and correct update counts at each saved step. The saved ZIPs
load with standard SB3 DQN. Checkpoint observers do not evaluate or train.

There are 99,900 new gradient updates per completed model. Final replay buffers
are saved; intermediate checkpoint ZIPs are for policy evaluation. Incomplete
runs restart from the pinned source rather than silently resuming without the
environment/RNG state. Completed, verified models can be reused on restart.
Source, configuration, ZIP and replay hashes are retained. No prior result is
overwritten. The original model's undocumented reward/configuration and shared
single-checkpoint initialization remain limitations of the report.

Training is sequential by default, as in the original project specification.
The user subsequently authorized up to nine concurrent CPU runs. Up to nine
independent Python processes may run, each with one Torch thread and separate RNG/environment/
optimizer/replay state. Fixed step budgets and the protocol remain unchanged;
the worker history records the execution policy. The supervisor was amended to
support nine workers and adopted the active first model without restarting it.
The original source archive is retained; `protocol.json` and the execution
amendment archive identify this orchestration-only change and its hashes.

Run from the repository with the existing virtual environment:

```powershell
python -u scripts/run_report_study.py
```

The runner captures the protocol and sources, trains all nine models, then
runs the convergence review and the final test comparison. To shorten elapsed
time, a separate read-only watcher evaluates development checkpoints as they
become available during training. It shares a hash-verified cache with the
final review and never accesses reserved test scenarios. An exclusive evaluation
lock prevents duplicate concurrent evaluation/cache writes. This changes only
execution timing; training budgets and the test-access rule remain unchanged.
Progress is recorded in `study.json`, per-run `training/*/status.json` and
`console/*.log`. The final report and figures are produced after evaluation.

A transient Windows file lock interrupted the supervisor status writer while all
nine training workers continued. The supervisor reattached those same processes
and now retries brief status-file locks. This execution recovery is recorded in
`protocol.json` and `provenance/execution_amendment_2.zip`; no learner was restarted
and no reward, environment or training budget was changed.

The study is complete: all nine models reached 100,000 steps, with 46 development
evaluations and ten reserved-test evaluations (including the frozen reference).
The [reviewed report](../results/pretrained_finetuning_100k/report.md) contains the
results, practical convergence assessment, emergency regressions and limitations.
M1 had the lowest reserved-test collision rate; M2 met every per-seed plateau
tolerance but had more test collisions than M0 and M1. No reward weights or
learning parameters were changed in response to these results.
