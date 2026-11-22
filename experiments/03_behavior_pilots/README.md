# 03 - Minimum-speed behavior diagnostics

Bounded M0 pilots to find a viable traffic-aware PPO baseline.
[Protocol and findings](docs/behavior_pilots.md).

| Location | Contents |
|---|---|
| [configs/behavior_pilots.yaml](configs/behavior_pilots.yaml) | Common traffic pilot settings |
| [scripts/run_behavior_pilots.py](scripts/run_behavior_pilots.py) | Screen, conditional confirmation and holdout workflow |
| [results/](results/) | Variant-specific models/logs/evaluations, shared probes and figures |
| [results/study.json](results/study.json) | Recorded candidates and screening decision |

Run from the repository root:

```powershell
python experiments/03_behavior_pilots/scripts/run_behavior_pilots.py
```

The runner reuses matching results and the controls from
[study 02](../02_fast_ppo/README.md). No candidate qualified, so no confirmation
training or new holdout evaluation was run. A future selected configuration would
be written inside this study's `configs/` folder.
