# 06 - Final 100k-step study

Formal report experiment: three rewards x three fine-tuning seeds, all initialized
from the same public DQN and trained for 100,000 additional steps.
[Protocol](docs/report_study_protocol.md) defines the design;
[results report](results/report.md) gives outcomes and limitations.

| Location | Contents |
|---|---|
| [configs/report.yaml](configs/report.yaml) | Final study configuration |
| [scripts/run_report_study.py](scripts/run_report_study.py) | Fixed-budget supervisor and training workers |
| [scripts/watch_report_development.py](scripts/watch_report_development.py) | Development-only checkpoint evaluator |
| [scripts/review_report_study.py](scripts/review_report_study.py) | Convergence assessment, reserved test and report generation |
| [scripts/final_review.py](scripts/final_review.py) | Detailed figure views from saved evaluation tables |
| [results/models/](results/models/) | Final policies, intermediate checkpoints and saved replay buffers |
| [results/training/](results/training/) | Monitor/progress logs and status files |
| [results/evaluation/](results/evaluation/) | Raw episodes, aggregates, paired comparisons and convergence assessment |
| [results/diagnostics/](results/diagnostics/) | Integrity, reward, emergency and value-estimate checks |
| [results/figures/](results/figures/) | PNG/PDF result and development plots |
| [results/playback/](results/playback/) | GIF viewing artifacts, excluded from formal evaluation |
| [results/provenance/](results/provenance/) | Frozen configuration, original sources and verification records |

From the repository root:

```powershell
python experiments/06_pretrained_finetuning_100k/scripts/run_report_study.py
python -m highway_rl.watch --reward M1 --seed 0 --fps 60
```

The runner reuses verified completed models. Shared learning, evaluation and
playback implementations remain in [src/highway_rl](../../src/highway_rl/);
the diagnostic helpers remain in [scripts](../../scripts/). Source checkpoint
inputs belong to [study 04](../04_pretrained_baseline/README.md).

Only paths and documentation changed during cleanup. Original text and source
snapshots are retained in [layout provenance](../_metadata/README.md); model
weights, replay buffers and numeric results are preserved.
