# Safety-Informed Reward Shaping for Highway Driving

An ENGR 501 project testing whether TTC and THW reward penalties improve learned
driving safety without substantially reducing speed. The completed report study
fine-tunes a public DQN on `highway-fast-v0`. Earlier PPO experiments are retained
separately. Within each comparison, only the reward differs. No rendering is used.

The **completed 100,000-step report study** uses `configs/report.yaml` and the pretrained
DQN baseline, with three rewards and training seeds 0, 1 and 2. Its frozen
[protocol](docs/report_study_protocol.md) records the checkpoints, fixed
1,000-step exploration decay, development/test split and convergence assessment.
Results are in `results/pretrained_finetuning_100k/`. The [full report](results/pretrained_finetuning_100k/report.md)
includes methodology, convergence, diagnostics and figures.

Across three fine-tuning seeds and 100 shared reserved test scenarios per model,
M0/M1/M2 collision rates were 9.67%/7.33%/11.00%, with speeds of
28.777/28.782/28.644 m/s. M1 had fewer collisions in every seed. M2 reduced
TTC/THW exposure and met all practical late-plateau tolerances, but did not improve
test collisions over M0 or M1. Emergency-response regressions remain a limitation;
the former constant-minimum-speed behavior is absent.

```powershell
python -u scripts/run_report_study.py
```

The runner trains all nine models and then evaluates development checkpoints
and the fixed final models on reserved test scenarios. It reuses verified
complete models on restart. The original `configs/experiment.yaml` remains the
native PPO experiment; it is not the report-study configuration.

To **watch the saved final models**, run from `highway-rl/`:

```powershell
.\.venv\Scripts\python.exe -m highway_rl.watch --reward M1 --seed 0 --episodes 3
```

The green car is the learned agent; surrounding vehicles are blue. Space
pauses/resumes; Esc, window close or Ctrl+C exits. The window title shows the
model, traffic seed, simulation time, speed and action. Arrow keys do not drive
the agent. Playback restores the model's recorded environment and uses greedy
actions. The default selects the final report study, rather than the original
`configs/experiment.yaml` PPO models.

Choose `--reward M0` or `--reward M2` to change reward models, and `--seed 1` or
`--seed 2` to change the training repetition. `--seed-start` selects traffic
scenarios independently of the training seed. To compare all three models on
the same initial traffic scene, one after another:

```powershell
.\.venv\Scripts\python.exe -m highway_rl.watch --reward all --seed 0 --episodes 1 --seed-start 50000
```

Playback defaults to **30 FPS**. Intermediate vehicle poses and the camera are
interpolated for display, while the fast task retains its native 5 Hz physics
and 1 Hz agent decisions. For a smoother live window:

```powershell
.\.venv\Scripts\python.exe -m highway_rl.watch --reward M1 --seed 0 --fps 60
```

Use `--fps 5` to view the fast task's original physics frames. The FPS must be a
whole multiple of the saved physics rate (5 Hz for fast, 15 Hz for native).
`--speed 0.5` gives half-speed viewing independently of FPS. Display interpolation
preserves model actions and simulation outcomes; interpolated poses are visual
estimates between actual states, not higher-frequency physics measurements.
To export looping GIFs without opening a window:

```powershell
.\.venv\Scripts\python.exe -m highway_rl.watch --reward all --seed 0 --episodes 1 --seed-start 50000 --fps 30 --gif-dir results/pretrained_finetuning_100k/playback
```

Each GIF has a JSON sidecar identifying the model, scenario and outcome. These
are viewing artifacts, separate from the formal evaluation tables. Optional
`--max-steps 10` exports a short clip. `--model path/to/model.zip` selects an
explicit saved model with its JSON; `--config configs/experiment.yaml` selects
the legacy native PPO experiment. No training is performed. The
[HighwayEnv rendering documentation](https://highway-env.farama.org/graphics/index.html)
describes the underlying renderer.

The original native PPO task uses CPU SB3 `MlpPolicy` and HighwayEnv 1.12.1
`highway-v0`: four lanes, 50 surrounding vehicles, (5, 5) kinematic observations,
five discrete actions, 15 Hz simulation, 1 Hz policy and 40-second episodes.

The separately authorized **fast-environment study** uses `configs/fast.yaml`.
Its pilot protocol, changes to the methodology, and findings are recorded in
[docs/fast_study.md](docs/fast_study.md). Original native-task results remain
separate from this study.

```powershell
python -u scripts/run_fast_study.py
python -m highway_rl.plots --config configs/fast.yaml --seeds 0 1 2
```

The workflow runs sequentially: a default M0 pilot, a conditional stronger-speed
pilot, then the frozen M0/M1/M2 comparison across three training seeds. Completed
models and evaluations are reused on restart. This is an experimental run, not
a smoke test. See the study document for budgets and development/test seeds.

The selected **pretrained baseline** is now a public Apache-2.0 DQN checkpoint.
On 50 shared fast-task episodes it averaged 28.74 m/s with 4 collisions,
versus 19.99 m/s and 4 collisions for the earlier PPO. It responds to traffic,
but still follows closely and changes lanes frequently. Source limitations,
validation results and the change from PPO to DQN are recorded in
[docs/pretrained_baseline.md](docs/pretrained_baseline.md).

The 5,000-step-per-model comparison is complete across seeds 0, 1 and 2.
Mean collision rates were M0 20.7%, M1 12.7% and M2 16.0%. M1 improved collision
count in all three seeds, with about a 1% mean-speed reduction. The added THW
term produced little headway benefit, and some policies failed controlled
emergency checks. See [docs/pretrained_repeats.md](docs/pretrained_repeats.md)
for results, limitations and the assessment of longer training. Results are in
`results/pretrained_finetuning_5k/`, with combined tables in `repeats/`.
To reproduce a training seed after activating the virtual environment, use:

```powershell
python -m highway_rl.fine_tune --config configs/pretrained.yaml --reward all --seed 0 --steps 5000
python -m highway_rl.evaluate --config configs/pretrained.yaml --reward all --seed 0
python -m highway_rl.plots --config configs/pretrained.yaml --seed 0
```

Each arm, including M0, starts from the same pretrained weights with fresh
replay data and optimizer state. Native fast-task speed reward 0.4 is common
to all arms. These results are kept separate from the PPO experiments.

## Install

Run commands from `highway-rl/`. The existing `.venv` already has the required
libraries. In PowerShell:

```powershell
.\.venv\Scripts\Activate.ps1
python -m pip install --no-build-isolation -e ".[test]"
```

For a fresh environment, first run `python -m venv .venv`, activate it, and use
the same install command. Dependencies are pinned in `pyproject.toml` and
`requirements.txt`; CUDA is unnecessary. Already satisfied dependencies,
including PyTorch, are reused. The `test` extra adds only pytest.

## Train, evaluate, compare

These commands train the three agents **sequentially**, evaluate each on the
same 20 traffic seeds using deterministic actions, and generate the report plots:

```powershell
python -m highway_rl.train --reward all --seed 0 --steps 10000
python -m highway_rl.evaluate --reward all --seed 0 --episodes 20
python -m highway_rl.plots --seed 0
```

Use `--reward M0`, `M1`, or `M2` to train/evaluate individually. To evaluate a
particular saved model:

```powershell
python -m highway_rl.evaluate --model results/native_ppo/models/<model-name>.zip --episodes 20
```

Keep its matching `.json` configuration next to the ZIP. Without `--model`,
evaluation selects the latest trained model per requested reward and training
seed. Plotting selects the most recent evaluation per reward and training seed;
it prints the selected model IDs in the summary CSV's `model_id` column and
records the source CSV paths. Use `--evaluations <M0.csv> <M1.csv> <M2.csv>` to
compare particular evaluations. It rejects comparisons with different evaluation
seeds/thresholds, task settings, base rewards, PPO settings, or budgets. Multiple
training seeds must be matched across rewards. Old runs remain available.

All commands accept `--config path/to/experiment.yaml` and `--output-dir path`.
Edit `configs/experiment.yaml` for the step budget, training seed, number of
evaluation episodes, first evaluation seed, safety thresholds, and penalty
weights. Command-line values override the corresponding YAML settings.
Evaluation seeds default to 10000 through 10019. Evaluation restores the saved
reward configuration and uses the current YAML's evaluation thresholds.

PPO completes rollouts of 2048 steps, so a requested 10,000 steps produces
10,240 actual steps. The model JSON records both. This budget is a practical
starting point and does not establish convergence. Larger budgets can be set
with `--steps`; no intermediate evaluations or parallel training are launched.

## Rewards and measurements

`R_native` is HighwayEnv's unmodified normalized reward:

- **M0:** `R_native`.
- **M1:** `max(0, R_native - 0.25 * f_TTC)`.
- **M2:** `max(0, R_native - 0.25 * f_TTC - 0.10 * f_THW)`.

`f = clip(1 - time / threshold, 0, 1)`. Initial reward thresholds are TTC 2 s
and THW 3 s; evaluation thresholds are TTC 1.5 s and THW 3 s.

Safety calculations read the complete physical simulator state, independently
of the policy's observation. Projected vehicle rectangles determine bumper
clearance and occupied lanes. During a lane change, both physically occupied
lanes contribute. The nearest forward leader by bumper clearance is selected
in each occupied lane; TTC and THW each use their most critical applicable
interaction. Forward leaders have centers at or ahead of the ego center.
Rear interactions are outside these longitudinal metrics.

TTC is clearance divided by positive longitudinal closing speed. THW is
clearance divided by positive ego longitudinal speed. Contact/overlap has
TTC zero, and THW zero when ego speed is positive. No leader means both are
undefined; non-closing traffic has undefined TTC; stationary ego has undefined
THW. Undefined values incur no penalty and remain blank in CSVs.

Evaluation samples **post-action states at 1 Hz**, including terminal states;
it does not claim to measure every 15 Hz simulation frame. Low-risk exposure
is the fraction strictly below its threshold among states with an applicable,
defined measurement. Non-closing positive-gap states are excluded from the TTC
denominator. Applicable-state counts are saved. If no states are applicable,
the episode's minimum and exposure are blank. Lane changes count observed
physical lane-index transitions, rather than lane-change commands.

Each evaluation CSV has one row per episode: collision occurrence, mean speed
(m/s), minimum TTC/THW (s), low-TTC/THW exposures, duration (s), lane changes,
step counts, applicable-state counts, and model/seed identifiers. New episode
CSVs also count all five action choices, separately from physical lane
transitions. The adjacent JSON records evaluation settings and means, including
collision rate.
Comparison summaries average per-episode values, omit undefined measurements,
and report how many episodes had applicable TTC/THW. Blank means never become
zero. Compare agents using these safety and efficiency metrics: **their shaped
training rewards have different definitions and are not directly comparable**.

## Outputs and verification

```text
results/
  native_ppo/                 Original highway-v0 PPO experiment (default config)
    models/                   Saved ZIPs and matching configuration JSONs
    training/                 Monitor and SB3 progress logs
    evaluation/               Episode CSVs and summaries
    figures/                  Plots for this experiment
  fast_study/                 Fast-task PPO pilots and reward comparison
  behavior_pilots/            Minimum-speed behavior diagnostics
  pretrained_candidates/     Downloaded source checkpoints and provenance
  pretrained_audit/          Baseline screening, confirmation and smoke checks
  pretrained_finetuning_5k/  Completed DQN pilots, seeds 0/1/2
  pretrained_finetuning_100k/ Completed report study and convergence/test results
  _metadata/                 Relocation record and original text metadata backup
```

Each experiment owns its models, logs, evaluations and figures. See
[results/README.md](results/README.md) for the directory index and the completed
pilot's combined tables. The completed 100,000-step study has its own directory,
so its report results remain separate from the 5,000-step pilots.

Timestamps prevent accidental overwrites. Model JSONs also record the native
environment settings, requested/actual steps, package versions, and PPO rollout
settings. SB3 Monitor records each completed episode's reward and length;
`progress.csv` includes total environment steps and PPO learning statistics.
Training plots use cumulative episode lengths for their step axis, with one
panel per reward and a five-episode moving mean. Results are ignored by Git.
With `--seeds`, comparison also saves an aggregate CSV; bars show means across
training seeds, with sample standard deviations and individual seed values.

```powershell
python -m pytest -q
```

The small test suite checks geometry, edge cases, reward formulas, native
environment compatibility, reproducibility, and a 64-step PPO train/save/reload/
evaluate/plot smoke run in a temporary directory. It does not run full experiments.
For a persistent smoke run, use a separate output directory:

```powershell
python -m highway_rl.train --reward M2 --seed 0 --steps 64 --rollout-steps 64 --output-dir results/smoke
python -m highway_rl.evaluate --reward M2 --seed 0 --episodes 2 --output-dir results/smoke
python -m highway_rl.plots --seed 0 --output-dir results/smoke
```

`--rollout-steps 64` shortens only the smoke test's rollout so a PPO update
actually occurs. Leave this option at its default 2048 for experiments.
Reproducibility assumes the recorded dependency versions and the same platform;
different library/hardware versions may change numerical results.
