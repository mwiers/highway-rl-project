# 02 - Fast-task PPO study

Test whether faster simulation, more training and a stronger speed incentive
remove the minimum-speed strategy. [Design and findings](docs/fast_study.md).

| Location | Contents |
|---|---|
| [configs/fast.yaml](configs/fast.yaml) | Selected common reward/task settings |
| [scripts/run_fast_study.py](scripts/run_fast_study.py) | Pilot selection and sequential three-seed runner |
| [results/default/](results/default/) | Native-speed-weight M0 pilot |
| [results/speed08/](results/speed08/) | Stronger-speed pilot and M0/M1/M2 comparison |
| [results/study.json](results/study.json) | Selection, models and evaluation references |

Each result variant owns `models/`, `training/`, `evaluation/` and `figures/`.
From the repository root:

```powershell
python experiments/02_fast_ppo/scripts/run_fast_study.py
python -m highway_rl.plots --config experiments/02_fast_ppo/configs/fast.yaml --seeds 0 1 2
```

Completed matching models/evaluations are reused. Shared PPO and metric code
remains in [src/highway_rl](../../src/highway_rl/).
