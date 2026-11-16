# Fast-task PPO: design and findings

## Question and changes

Could cheaper simulation and a larger practical budget yield a useful reward
comparison? `highway-fast-v0` changed the original task to three lanes, 20 NPCs,
5 Hz physics and 30 s episodes; decisions stayed at 1 Hz. NPC-NPC collision
checking was disabled by the native fast task. This was a task revision, not an
isolated simulator-speed ablation.

All arms retained native (5,5) kinematics, five actions and the same safety
measurements. PPO requested 30,000 steps and completed 30,720 per model.

## Selection protocol

1. Train M0 at native speed weight 0.4; evaluate on development seeds 20000-20019.
2. If mean speed was at most 20.5 m/s, test the separate 0.8-speed-weight pilot.
3. Freeze the selected common base reward before M1/M2 and final evaluation.
4. Compare M0/M1/M2 across training seeds 0/1/2 on 50 shared cases, 10000-10049.

The trigger fired. Weight 0.8 was retained for this study, although it did not
resolve the behavior. M0 here is consequently a modified native-reward baseline.

## Findings

Every final model selected SLOWER on every evaluated decision and made no lane
changes. All nine policies produced the same episode metrics despite distinct
weights and completed PPO updates:

| Collision rate | Mean speed | Low-TTC exposure | Low-THW exposure |
|---:|---:|---:|---:|
| 4% | 20.015 m/s | 0.585% | 51.667% |

Collisions occurred on cases 10028 and 10041 after a leader slowed below the
minimum ego target of 20 m/s. Undefined TTC remained blank. The 450 model-episodes
reuse 50 traffic cases; identical results are not evidence of population certainty.

Measured training throughput was about 10.2 times the native pilot. Faster
iteration was useful, but this PPO setup remained unsuitable for the intended
traffic-aware reward comparison. [Manifest](../results/study.json) and
[selected results](../results/speed08/) contain the evidence.
