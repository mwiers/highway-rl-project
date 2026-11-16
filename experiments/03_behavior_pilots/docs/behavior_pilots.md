# PPO behavior pilots: diagnostic sequence

## Purpose

Separate inability to learn acceleration from failure to choose useful actions
in traffic. All traffic pilots used M0, native fast-task traffic, speed weight
0.8, seed 0 and 30,720 steps. Each changed one setting from the existing control.

## Tests actually run

| Test | Change | Finding |
|---|---|---|
| Empty road | Remove NPCs; otherwise default PPO | 29.975 m/s, no collisions in 10 episodes, always FASTER |
| Shorter rollout | 512 instead of 2048 | Traffic policy still always SLOWER |
| Discount | Gamma 0.95 instead of 0.99 | Traffic policy still always SLOWER |
| Exploration | Entropy coefficient 0.01 instead of 0 | Traffic policy still always SLOWER |

On 20 shared development cases, all traffic variants matched the control:
20.004 m/s, one collision, no lane changes and 100% SLOWER actions. Their weights
and intended update settings were distinct. Action probabilities varied with
traffic, but the deterministic selected action did not.

## Decision rules and outcome

A candidate needed over 0.5 m/s improvement without extra screening collisions.
Qualifying candidates would repeat with seed 1, pass free/close-leader action
probes, then enter a fresh holdout. **None qualified**, so those later stages
were not executed and no traffic-aware configuration was selected.

The empty-road result shows that acceleration could be learned in that simpler
setting. These small, single-seed traffic pilots do not establish a universal
failure of PPO or identify a unique cause of the minimum-speed strategy.

[Summary](../results/summary.csv), [probes](../results/probes/) and
[manifest](../results/study.json) retain the measurements and screening evidence.
