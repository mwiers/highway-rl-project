# 5k fine-tuning: seed-0 pilot

## Purpose

Check whether the selected DQN could adapt to M0/M1/M2 within a short budget.
The [folder guide](../README.md) describes common settings and commands. All
three arms received equal additional training, including the M0 control.

## Development results

Fifty shared scenarios, 42000-42049; deterministic policy actions:

| Policy | Collisions | Mean speed | Low-TTC exposure | Low-THW exposure |
|---|---:|---:|---:|---:|
| Frozen reference | 9/50 | 28.205 m/s | 11.13% | 94.46% |
| M0 | 11/50 | 28.221 m/s | 16.13% | 95.20% |
| M1 | 6/50 | 27.446 m/s | 9.46% | 95.67% |
| M2 | 11/50 | 28.345 m/s | 10.47% | 94.44% |

M1 reduced collisions and TTC exposure with a 2.75% speed reduction versus M0.
M2 did not improve collision count. Constant minimum-speed behavior was absent.
Training took about 8.6 minutes for the three arms.

## Diagnostic limitation and next step

In two close-leader fixtures, the frozen reference and M0 braked safely; M1
failed one and M2 failed both. Aggregate improvement therefore did not establish
robust emergency response. These were one-second synthetic tests, separate from
the random-traffic episodes.

The pilot justified repeating the same design with seeds 1 and 2 before a longer
study. These development results were not used as final held-out evidence.

[Summary](../results/summary.csv), [paired comparisons](../results/paired_comparisons.csv),
[close-leader checks](../results/close_leader_check.csv) and
[manifest](../results/study.json) retain the measurements.
