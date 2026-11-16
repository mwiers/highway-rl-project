# Results directory

Experiment outputs live inside their experiment directory. Models, training
logs, evaluation tables and figures should never be written directly here.

| Directory | Contents |
|---|---|
| `native_ppo/` | Original `highway-v0` M0/M1/M2 experiment; models, training, evaluation and figures. Default `configs/experiment.yaml` output. |
| `fast_study/` | `highway-fast-v0` PPO study. `default/` and `speed08/` contain separate reward settings; the root manifest describes their selection. |
| `behavior_pilots/` | Empty-road and traffic diagnostics. Each training variant owns its artifacts; shared comparison figures and the manifest belong to this experiment. |
| `pretrained_candidates/` | Source checkpoint downloads, pinned repository metadata, licenses and checksums. These are inputs, separate from experiment outputs. |
| `pretrained_audit/` | Initial screening, `confirmation/` evaluation and `smoke/` verification of the selected source model. |
| `pretrained_finetuning_5k/` | Completed 5,000-step DQN reward comparison across fine-tuning seeds 0, 1 and 2. |
| `pretrained_finetuning_100k/` | Completed report experiment: 100,000 additional steps per reward/seed, checkpoint convergence review, reserved-test comparison and reviewed report. |
| `_metadata/` | Directory relocation record and a compressed copy of the original text metadata. Historical console logs and all original model archives remain unchanged. |

Within a training experiment, use `models/`, `training/`, `evaluation/` and
`figures/`. Nested pilot/configuration folders use the same arrangement.
Comparison figures for multiple variants belong at their experiment's shared
level, alongside its manifest, rather than at the top of `results/`.

For the completed DQN pilot:

- `pretrained_finetuning_5k/models/` and `training/` contain all nine models/runs.
- Its root `study.json`, `summary.csv` and `evaluation/` describe the initial
  seed-0 pilot. The `repeats/seed1/` and `repeats/seed2/` folders hold the repeats.
- `pretrained_finetuning_5k/repeats/aggregate.csv` and `summary_by_seed.csv`
  contain the combined results; `repeats/figures/` contains the three-seed figure.
- Shared frozen-reference evaluations are reused by path, rather than counted
  as additional independent reference runs.

The original studies are retained. Their metadata and summary path references
were updated after relocation; numeric results, weights and training settings
were preserved. `_metadata/layout_migration.json` records the moves, hashes and
reference checks. Its backup archive contains original text metadata for audit.

The 100,000-step report experiment uses its own output directory and frozen
configuration. `pretrained_finetuning_100k/study.json` records completion;
`protocol.json` and `provenance/` retain the protocol and sources. The runner is
`python -u scripts/run_report_study.py`; it reuses verified completed models.
The [final report](pretrained_finetuning_100k/report.md) contains the results and
reviewed interpretation. Mean reserved-test collision rates were M0 9.67%,
M1 7.33% and M2 11.00%; M1 retained essentially the same speed as M0.
The experiment's `figures/final_test_detail.pdf` and
`figures/development_convergence_detail.pdf` provide readable report figures.
