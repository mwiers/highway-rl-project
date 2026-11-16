# 05 - Pretrained DQN: 5k pilot and seed repeats

This folder contains both the initial seed-0 pilot and the seed-1/2 confirmation.
They correspond to methodology steps 5 and 6. [Pilot findings](docs/pretrained_results.md)
and [three-seed findings](docs/pretrained_repeats.md) cover their separate evidence.

| Location | Contents |
|---|---|
| [configs/pretrained.yaml](configs/pretrained.yaml) | Shared short-run fine-tuning and reward settings |
| [scripts/](scripts/) | Local entry points for pilot and repeat review |
| [results/models/](results/models/) | All nine policies and JSON sidecars |
| [results/training/](results/training/) | All nine training logs |
| [results/evaluation/](results/evaluation/) | Seed-0 episode data and standard summaries |
| [results/repeats/](results/repeats/) | Seed-1/2 evaluations and combined three-seed tables/figures |
| [results/study.json](results/study.json) | Seed-0 run manifest |

Every arm, including M0, started from the [same source](../04_pretrained_baseline/README.md)
with fresh replay and optimizer state. Each received 5,000 steps and 4,900
updates: LR 0.0001, gamma 0.9, native fast-task speed weight 0.4, 100-step warmup,
and epsilon 0.10 to 0.03 over 1,000 steps. Evaluation used 50 shared development
cases, 42000-42049. The final test set was reserved for study 06.

From the repository root:

```powershell
python -m highway_rl.fine_tune --config experiments/05_pretrained_finetuning_5k/configs/pretrained.yaml --reward all --seed 0 --steps 5000
python experiments/05_pretrained_finetuning_5k/scripts/review_pilot.py --seed 0
python experiments/05_pretrained_finetuning_5k/scripts/review_repeats.py
```

Use `--seed 1`/`2` for a training repeat and its pilot review. Use a separate
`--output-dir` for new studies; the review commands above target the retained
study. Shared implementations remain in [src/highway_rl](../../src/highway_rl/)
and [scripts](../../scripts/), because the 100k study reuses their diagnostics.
