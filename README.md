# Safety-informed reward shaping for highway driving

ENGR 501 project comparing native reward (**M0**), TTC shaping (**M1**) and
TTC + THW shaping (**M2**). The final study fine-tunes a fixed public DQN in
`highway-fast-v0`. [Study context and seven-step methodology](docs/STUDY_OVERVIEW.md).

Run all commands from **`highway-rl/`**. Shared learning, evaluation, safety,
plotting and playback code stays in `src/highway_rl/`; shared diagnostic tools
stay in `scripts/`. Each numbered study owns its configuration and artifacts.

## Setup

The existing `.venv` is ready to use. For a fresh installation:

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --no-build-isolation -e ".[test]"
```

For subsequent sessions, activate `.venv`. Dependencies are pinned; CPU works.

## Watch the final models

```powershell
python -m highway_rl.watch --reward M1 --seed 0 --episodes 3 --fps 60
```

The green car is the agent. **Space** pauses/resumes; **Esc** or window close
exits. `--reward M0`/`M2` changes the model; `--seed 1`/`2` selects a training
repetition. `--seed-start` selects traffic independently of the training seed.
Compare the three models sequentially on the same scenario:

```powershell
python -m highway_rl.watch --reward all --seed 0 --episodes 1 --seed-start 50000
```

Display defaults to 30 FPS. `--fps 60` adds smoother interpolation;
`--fps 5` shows the final task's original frames. Physics remains 5 Hz and
agent decisions 1 Hz. `--speed 0.5` slows display only. Interpolated poses are
visual estimates between simulated states. Playback performs no training.

Export GIFs with `--gif-dir experiments/06_pretrained_finetuning_100k/results/playback`.
An explicit `--model path/to/model.zip` loads that model and its adjacent JSON.

## Train, evaluate and compare

Example: a new 5k fine-tuning run, kept separate from the completed study:

```powershell
$studyConfig = "experiments/05_pretrained_finetuning_5k/configs/pretrained.yaml"
$runOutput = "experiments/05_pretrained_finetuning_5k/results/new_run"
python -m highway_rl.fine_tune --config $studyConfig --reward all --seed 0 --steps 5000 --output-dir $runOutput
python -m highway_rl.evaluate --config $studyConfig --reward all --seed 0 --episodes 50 --seed-start 42000 --output-dir $runOutput
python -m highway_rl.plots --config $studyConfig --seed 0 --output-dir $runOutput
```

`--reward all` runs arms sequentially. Use `--reward M0`, `M1` or `M2` for one
arm. Change the study YAML or CLI budget, seed and evaluation options for new
experiments. Saved JSON sidecars restore each model's task and reward settings.
Keep each JSON next to its ZIP. Evaluation uses deterministic actions and fixed
traffic seeds. Compare matching tasks, budgets and seed sets; shaped training
returns are not comparable across rewards.

For native PPO, use `highway_rl.train` and the configuration in study 01.
The complete nine-model report workflow is:

```powershell
python experiments/06_pretrained_finetuning_100k/scripts/run_report_study.py
```

It reuses verified completed models. New formal studies should use a separate
configuration/output directory. The final study's reserved test cases have
already been evaluated; avoid using them to tune a follow-up experiment.

## Study history

- [01 Native PPO](experiments/01_native_ppo/README.md): initial reward comparison.
- [02 Fast PPO](experiments/02_fast_ppo/README.md): faster simulation and stronger speed incentive.
- [03 Behavior pilots](experiments/03_behavior_pilots/README.md): empty-road and PPO-setting diagnostics.
- [04 Pretrained baseline](experiments/04_pretrained_baseline/README.md): source checkpoint and behavioral validation.
- [05 5k fine-tuning](experiments/05_pretrained_finetuning_5k/README.md): initial pilot and three-seed confirmation.
- [06 100k final study](experiments/06_pretrained_finetuning_100k/README.md): fixed-budget convergence review and reserved test.

The [experiment index](experiments/README.md) explains the layout. The final
[results report](experiments/06_pretrained_finetuning_100k/results/report.md)
contains the measured comparison and limitations. Large generated artifacts
are local and ignored by Git.

## Verify the installation

```powershell
python -m pytest -q
```

Checks cover safety calculations, reward behavior, short train/save/reload
workflows, checkpoint integrity and playback parity. They do not run full studies.
