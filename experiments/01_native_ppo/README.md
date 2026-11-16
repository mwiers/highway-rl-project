# 01 - Native PPO baseline

Initial M0/M1/M2 comparison: native `highway-v0`, four lanes, 50 surrounding
vehicles, 15 Hz physics, 1 Hz decisions and 40 s episodes. Default SB3 PPO
requested 10,000 steps and completed 10,240 because of 2,048-step rollouts.

All arms settled near the minimum 20 m/s target speed. This motivated a faster
iteration platform and baseline diagnostics; it did not establish that safety
shaping was ineffective.

| Location | Contents |
|---|---|
| [configs/](configs/) | Original PPO task, budget, reward and evaluation settings |
| [results/models/](results/models/) | Three saved policies and JSON sidecars |
| [results/training/](results/training/) | Monitor and SB3 logs |
| [results/evaluation/](results/evaluation/) | Per-episode measurements and summaries |
| [results/figures/](results/figures/) | Training and comparison plots |

Shared training/evaluation/plot code remains in [src/highway_rl](../../src/highway_rl/).
From the repository root:

```powershell
python -m highway_rl.train --config experiments/01_native_ppo/configs/experiment.yaml --reward all --seed 0 --steps 10000
python -m highway_rl.evaluate --config experiments/01_native_ppo/configs/experiment.yaml --reward all --seed 0
python -m highway_rl.plots --config experiments/01_native_ppo/configs/experiment.yaml --seed 0
```

Use a separate `--output-dir` for new runs. Existing results are retained.
