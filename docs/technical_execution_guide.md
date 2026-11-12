# Technical execution guide

Status on 2026-11-12: **No experimental runs yet.** Step 2 implements code and
simulation-free tests only. No real environment was constructed/reset/stepped,
no PPO optimization ran, and no genuine models, driving data, report figures or
videos were generated. Synthetic fixture artifacts exist only in temporary test
directories and are labeled as such. The Step 1 inspection remains historical
evidence; it does not verify the newly implemented real pipeline.

## Setup and safe checks now

From `SimRepo/highway-rl/` in PowerShell:

```powershell
python -m venv --system-site-packages .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m pip install --no-build-isolation --no-deps -e .
.\.venv\Scripts\python.exe -m pytest -q tests/test_config.py tests/test_safety.py tests/test_rewards.py tests/test_metrics.py tests/test_results.py tests/test_plots.py tests/test_pipeline.py
.\.venv\Scripts\python.exe -m compileall -q src tests
git diff --check
```

The targeted suite uses fake vehicles, canned transitions and a mocked PPO
class. An autouse fixture blocks real `gym.make`, HighwayEnv reset/step and real
PPO learning. `tests/test_environment.py` remains unchanged and was **not run**.
`test_integration_deferred.py` contains real checks for later execution, not
claims of current compatibility. Real tests are collection-marked and skipped
unless `--run-simulation` and an explicitly authorized config are provided.
Do not enable these controls during this assignment.

The editable install is necessary for the documented `python -m` commands;
pytest can also find the package through its configured `src/` path.
All four modules (`train`, `evaluate`, `results`, `plots`) support `--help`.
Training/evaluation commands currently fail with exit code 2 and an
`execution.authorized` error before creating files or calling the simulator.
The plotting CLI refuses empty input without creating an output directory.

## Inspected dependencies

| Component | Current version |
|---|---|
| Python | 3.10.11 |
| HighwayEnv / Gymnasium | 1.12.1 / 1.4.0 |
| PyTorch | 2.14.1 metadata; imported runtime 2.14.1+cpu |
| Stable-Baselines3 | 2.9.2, installed only in `.venv` |
| NumPy / pandas / matplotlib | 1.26.4 / 2.3.3 / 3.10.8 |
| PyYAML / pytest | 6.0.3 / 9.2.0 |
| setuptools | 84.2.1 in `.venv` (required by existing PyTorch) |

SB3's installed metadata requires Gymnasium `>=0.29.1,<2.0`, PyTorch `>=2.8,<3.0`
and NumPy `>=1.20,<3.0`. Those requirements and imports pass; real HighwayEnv/SB3
interaction has **not** been tested. CUDA availability was false. Device is
still an explicit approval-required config choice, not an inferred setting.
No simulator or PyTorch package was upgraded. Only missing SB3 and its required
local setuptools update were installed, then this project was installed editable.

`pip check` finds a pre-existing inherited optional-package conflict:
`opencv-python 4.13.0.92` requires NumPy `>=2` on Python 3.9+, while the project
retains 1.26.4. OpenCV is unused here; no dependency was changed to conceal the
conflict. The tested pipeline imports and synthetic tests pass. Review/isolate
that optional package before treating the whole shared environment as clean.

## Approvals and execution gates

The checked-in YAML remains disabled and scientifically incomplete. Setting
only `execution.authorized: true` is insufficient. Before any later simulation:

1. Obtain explicit Prompter authorization for the particular simulation checks.
2. Approve the physical safety measurement convention and the common evaluation
   TTC/THW thresholds. Select `reward.geometry.convention` only after review and
   set its `approved` flag accordingly. Calculators/storage already follow the
   specification's fixed None/blank/null missing-value convention; reward
   handling for missing values is a separate pending decision.
3. Fill and approve **one shared** `ppo.hyperparameters` dictionary and
   `ppo.policy_kwargs`, device and `n_envs=1`. `ppo.proposed_defaults` and
   `proposed_policy_kwargs` record inspected SB3 defaults as candidates only;
   they are never copied automatically into executable settings. All selected
   fields must be explicit. The current interface supports Tanh/Adam MLPs and
   the native discrete actions, with no treatment-specific overrides.
4. Approve training seeds, a verification budget/short-run maximum, recovery
   checkpoint frequency (explicit 0 disables checkpoints), and validation/final
   scenario lists/counts. Fill `eval_frequency` and positive common evaluation
   thresholds. Training, validation and final seeds must be unique/disjoint.
   Counts must match list lengths. List order is used for every policy.
5. For later verification, choose `execution.mode: verification`; name one
   treatment/seed and supply an explicit bounded `--timesteps` override.
   `training.total_timesteps` can initially be the explicitly approved
   verification budget; it is not an automatic commitment to the provisional
   200k-step final budget. Both budgets must align with PPO `n_steps`; neither
   silent rounding nor overshoot is allowed. Batch size must divide the
   single-environment rollout and exceed one.
6. Only after real integration and timing review, freeze equal full budgets and
   protocol settings, choose `execution.mode: experiment`, and explicitly
   confirm `execution.integration_verified: true`. Held-out final evaluation
   additionally requires `evaluation.protocol_frozen: true` and
   `evaluation.final_authorized: true`.

Both real CLIs preflight the entire requested treatment/seed matrix before
constructing environments or loading models. **HighwayEnv's constructor itself
calls reset**, so even `gym.make` belongs behind the gate. The legacy native
factory is also guarded. `--all` cannot accept a short-run override; it will
currently refuse M1/M2 before starting M0. No flag bypasses approvals.

M0 requires no safety reward function. M1/M2 additionally require approved
`threshold_s`, `penalty_weight`, `shape`, literature `reference` and explicit
missing-value handling. **No penalty curve is implemented or registered.**
Filling these fields alone cannot enable M1/M2: a later authorized code change
must implement the chosen function in `build_penalty` and update the treatment
validator. There is no inferred hinge, exponential, binary threshold or cap.
The neutral missing-value rule exists only as an opt-in interface and synthetic
test fixture; it has not been approved for scientific use.

Legacy `training.seeds`, `reward.leader_selection` and `reward.gap_definition`
remain null for Step 1 compatibility and cannot override canonical settings.
Use `training.training_seeds` and `reward.geometry.convention`. Legacy
`reward.active_model` stays M0; new CLIs select treatment explicitly.

## Proposed geometry: decision required

`occupied_lane_projected_rectangles_v1` is implemented behind an approval gate,
not selected in YAML. Its precise proposal is:

- Use all true `road.vehicles`, not the four nearby objects in the policy
  observation. Select the nearest vehicle with nonnegative center-x separation
  and the same **occupied** `lane_index` as ego. Exclude ego, adjacent lanes and
  rear-center vehicles. No target-lane anticipation or lane-membership margin.
- On the fixed straight x-axis highway, project each oriented rectangle onto x:
  `half_extent = (abs(cos(heading))*LENGTH + abs(sin(heading))*WIDTH)/2`.
  Subtract both extents from center separation to obtain clear gap in metres.
  This follows the installed polygon geometry and handles unequal lengths;
  it is a projected-clearance convention, not a generic curved-road solution.
- Compute TTC from positive gap / positive longitudinal closing speed, and THW
  from positive gap / positive ego longitudinal speed. Non-closing TTC, stopped
  ego THW, absent leaders, nonfinite geometry and nonpositive gaps are undefined.
  A stopped ego can still have TTC if the leader moves toward it. Off-road
  measurements are undefined. Collision is recorded separately.
- During lane changes use the occupied index at each sample; the diagnostic
  `lane_transition` flag means target index differs from occupied index, not
  that a geometrically complete lane change has finished. Count actual occupied
  index changes from the reset lane, including a crossing and return as two
  transitions. No command counts, hysteresis or lane-settling criterion is
  silently added. Approve this convention or request another before execution.

The shared calculator is used by both the reward-wrapper interface and common
metrics. True physical state is available to reward/measurement code only; the
agent still receives the native `(5,5)` observation and five actions.
M0 is created as the native class without a reward wrapper. The proposed
M1/M2 wrapper calls the native step exactly once, then adds approved terms on
that same post-transition state, retaining native normalization/on-road logic.
Info diagnostics contain native, TTC, THW and total components; the Gymnasium
step tuple and policy input are unchanged. M2 reuses exactly M1's TTC term.

## Future commands — DO NOT EXECUTE NOW

Replace every `<...>` placeholder with a Prompter-approved value. All commands
below additionally require the approvals/settings described above.

```powershell
# Later authorized native/SB3 compatibility and short training/reload checks:
.\.venv\Scripts\python.exe -m pytest -q tests/test_environment.py --run-simulation --simulation-config configs/experiment.yaml
.\.venv\Scripts\python.exe -m pytest -q tests/test_integration_deferred.py --run-simulation --simulation-config configs/experiment.yaml -k "native_equivalence or authorized_short"

# Alternatively invoke the prepared short-run CLI explicitly:
.\.venv\Scripts\python.exe -m highway_rl.train --config configs/experiment.yaml --treatment M0 --seed <approved-seed> --timesteps <approved-short-budget>

# After real verification, timing review, approved penalty implementation and protocol freeze:
.\.venv\Scripts\python.exe -m highway_rl.train --config configs/experiment.yaml --all
.\.venv\Scripts\python.exe -m highway_rl.evaluate --config configs/experiment.yaml --split final --all

# Read saved outputs only; no retraining/evaluation:
.\.venv\Scripts\python.exe -m highway_rl.results --config configs/experiment.yaml --split final
```

`plots` also exports the final tables, so choose it **instead of** the final
`results` command above if both tables and figures are wanted:

```powershell
.\.venv\Scripts\python.exe -m highway_rl.plots --config configs/experiment.yaml
```

For a single policy, evaluation also supports
`--split validation --treatment M0 --seed <approved-seed>` with the same config
argument. Real M1/M2 integration tests are written but must remain deferred
until the functions are approved and implemented. They intentionally fail
closed in the current code. No render/video CLI is provided in this phase.

## Eventual artifacts and provenance

Relative `output.root` is anchored at the repository containing `configs/`,
independent of the shell's current directory. Runs are isolated as follows:

```text
results/
|-- verification/M0/seed_<id>/          # later short checks, excluded from reports
|-- runs/<M0|M1|M2>/seed_<id>/
|   |-- config_snapshot.json
|   |-- manifest.json
|   |-- final_model.zip
|   |-- training.monitor.csv           # within-treatment episode-return diagnostics
|   |-- sb3/progress.csv
|   |-- checkpoints/<model-id>_<actual-steps>_steps.zip
|   |-- validation/step_<actual-steps>/
|   |-- validation/final/              # after the last PPO update
|   |-- validation/replay_final/       # optional explicit validation replay
|   `-- final/                        # held-out final-step model evaluation
|-- summaries/final/
|   |-- seed_level.csv
|   |-- treatment_summary.csv
|   |-- report_table.csv
|   `-- report_table.md
`-- figures/{learning_curves,safety_comparison,safety_efficiency}.png
```

Each evaluation directory contains `steps.csv`, `episodes.csv`, its exact
`evaluation_config.json` and completion/provenance `evaluation_manifest.json`.
Failed evaluations instead retain an `error.json`; incomplete data cannot be
exported as completed results. Run directories are exclusively reserved, even
after failure; retries require an explicitly chosen new output root. Existing
models, CSVs, figures and report directories are never silently overwritten.
Only the known run manifest is updated atomically as its status changes.

Manifests record exact config/SHA-256 hash, method hash, source commit/dirty
status, Python/packages/hardware, selected PPO/network settings and resolved
device, reward definitions/references, seeds, requested/actual steps, wall time,
errors and checkpoints. Wall time includes validation and I/O; it is not a pure
optimizer-throughput measurement. No timing data was collected in Step 2.

Model IDs combine treatment, training seed and training config hash. Method
hashes ignore permission/output-path changes, allowing later authorization of
held-out evaluation without permitting scientific-method changes. CSV config
hashes identify the training snapshot; evaluation manifests additionally record
the exact execution config hash. CSV identifiers and ordered scenario lists are
cross-checked against both manifests before report loading.

Final testing always loads `final_model.zip`, never the highest shaped-return
checkpoint. Periodic validation uses a separate environment, scheduled by actual
environment timesteps with `n_envs=1`. Intermediate callbacks evaluate the
policy available at that decision boundary; final validation occurs after the
last PPO update. Training returns are diagnostics within a treatment, not a
common safety score. SB3 Monitor and CSV logging are used directly.

Python, NumPy, torch and PPO use the approved training seed. The first policy
reset is seeded explicitly; subsequent training resets continue that simulator
RNG stream. Recreated action samplers use deterministic seeds derived from
`SeedSequence([training_seed, reset_index])`. Evaluation resets each assigned
scenario and seeds its action sampler after reset. Deterministic predictions
are used. Reproducibility across hardware/package versions is not guaranteed.

## CSV schemas and metric conventions

`results.py` defines ordered typed `STEP_SCHEMA` and `EPISODE_SCHEMA`; booleans
store as 0/1, missing safety values as blank CSV / JSON null / Python None.
NaN, infinity, missing IDs and inconsistent applicability counts are rejected.

Both granularities identify `model_id`, `treatment`, `training_seed`,
`scenario_seed`, `episode_id`, `evaluation_split`, `checkpoint_id`, actual
training `timesteps`, `config_version`, `config_hash` and `run_kind`.

Step columns: `step_index`, `sim_time_s`, `decision_interval_s`,
`ego_speed_mps`, occupied `lane_index`, `action`, `collision`, `terminated`,
`truncated`, `ttc_s`, `thw_s`, `ttc_applicable`, `thw_applicable`,
`ttc_reason`, `thw_reason`, `lane_transition`.

Episode columns: collision/termination/truncation flags, `completion_reason`,
`episode_duration_s`, `mean_speed_mps`, `lane_changes`, `total_samples`,
`decision_interval_s`, both thresholds in seconds, `min_ttc_s`, `min_thw_s`,
`ttc_valid_samples`, `thw_valid_samples`, `low_ttc_samples`, `low_thw_samples`,
`low_ttc_fraction`, `low_thw_fraction`.

All state metrics sample **post-step once per policy decision**, at the native
1-Hz rate, including the final transition once. No initial reset sample or
15-Hz physics samples enter denominators. Speed is physical ego longitudinal
speed, not normalized observation speed. Mean speed is the arithmetic mean of
the fixed-interval post-step samples. Duration is elapsed simulator seconds.
Collision is taken from actual crashed state, never every termination or a
reward cutoff; time-limit truncation and non-collision termination stay distinct.

Low-margin fractions use **strictly below** the approved threshold / all valid
samples for that measure. A zero valid denominator yields null, never zero.
These are fractions of sampled applicable states, not independent near-crash
events. Minimums exclude undefined states; all-missing episodes have null
minimums. Applicable counts and coverage expose differences in encountered
leaders/closing situations. Future trajectories may differ after policies act;
pairing guarantees the same seeded initial scenarios, not identical traffic.

Aggregate each trained policy first: collision episodes / all episodes, mean
episode speed/duration/lane transitions, mean applicable episode minima, pooled
within-policy low-margin samples / applicable samples, and valid/total coverage.
Export valid episode/sample counts. Then compute equal-weight treatment means
and **sample** SD between training seeds, never a pooled SD pretending that
evaluation episodes are independently trained agents. Missing metric estimates
are omitted from that metric's mean with their available-seed count shown; SD
is null with fewer than two available trained seeds. Coverage remains visible.
Report achieved training-seed n (target 3), not n=300 trained models.

Plots read completed saved records only. Learning curves use common validation
collision/low-margin metrics against actual training steps with per-seed traces;
safety comparisons show between-seed spread; the tradeoff uses speed (m/s) and
collision fraction. Compact tables show mean ± SD and available/total seed
counts. Thresholds are stated in the table preamble and machine-readable data.
All synthetic plotting tests write labeled figures exclusively under `tmp_path`.

Upstream references consulted alongside installed source:
[SB3 PPO](https://stable-baselines3.readthedocs.io/en/master/modules/ppo.html),
[SB3 callbacks](https://stable-baselines3.readthedocs.io/en/master/guide/callbacks.html),
[HighwayEnv](https://highway-env.farama.org/quickstart/).
Installed signatures/source and metadata are the implementation reference.
