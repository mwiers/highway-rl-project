# Final study protocol

## Question and controls

Does TTC shaping, with or without THW shaping, improve collision avoidance
without substantially reducing speed? The comparison is conditional on one
fixed pretrained DQN. Original upstream training code/task details are incomplete;
see [source validation](../../04_pretrained_baseline/docs/pretrained_baseline.md).

| Setting | Fixed value |
|---|---|
| Task | HighwayEnv 1.12.1, native highway-fast-v0 |
| Traffic/timing | 3 lanes, 20 NPCs, 5 Hz physics, 1 Hz decisions, 30 s episodes |
| Observation/actions | Native 5x5 kinematics; five discrete actions |
| Initialization | Same pinned online/target weights; source records 460k pretraining steps |
| Algorithm | SB3 DQN, 256x256 ReLU, gamma 0.9, LR 0.0001 |
| Replay/updates | Fresh buffer/optimizer, capacity 100k, batch 64, warmup 100; one update/step |
| Target/exploration | Target interval 1000; epsilon 0.10 to 0.03 over first 1000 steps |
| Budget/seeds | 100k additional steps x M0/M1/M2 x seeds 0/1/2; 99,900 updates/model |
| M0 | Native reward, common speed weight 0.4 |
| M1 | max(0, native reward - 0.25 * TTC penalty), threshold 2 s |
| M2 | M1 with additional 0.10 * THW penalty, threshold 3 s, floor 0 |
| Development | 50 shared scenarios 42000-42049 at 5k/25k/50k/75k/100k |
| Primary test | 100 shared reserved scenarios 50000-50099; final 100k models only |

Penalties use `clip(1 - time/threshold, 0, 1)`. Safety reads physical bumper
clearance and occupied lanes, separately from policy observations. Evaluation
uses greedy actions and post-action measurements at 1 Hz; low-TTC/THW thresholds
are 1.5/3 s. Undefined values remain undefined. Episode means weight short and
full episodes equally. Training returns differ by reward and are not cross-arm
performance measures.

## Convergence and test access

Assess 50k/75k/100k development ranges against predeclared practical tolerances:
4 pp collisions, 0.5 m/s speed, and 3 pp each for TTC/THW exposure. Check both
aggregate and individual seeds. These are engineering stability checks, not
statistical proof or optimality. No checkpoint was chosen using test results.
The final budget and weights remained fixed after development trends appeared.

## Execution and integrity

Up to nine independent CPU workers used one Torch thread each. Checkpoints were
saved after SB3 gradient updates; a test verified tensor equality with ordinary
DQN. All nine initial states were fresh except for shared policy tensors. Source,
model, replay and evaluation hashes were checked. The first 5k tensors reproduced
the previous pilots. A supervisor file-lock recovery did not restart learners.

The native fast task retains ego collisions but disables NPC-NPC collision checks.
Target speeds are 20/25/30 m/s; observations include only four other vehicles.
These constraints and longitudinal-only risk measures limit safety interpretation.

[Frozen configuration](../results/provenance/config.yaml),
[protocol record](../results/protocol.json) and
[completion verification](../results/provenance/completion_verification.json)
retain exact settings and evidence. Original source archives remain unchanged
historical snapshots; [layout provenance](../../_metadata/README.md) records the
later documentation/path relocation.
