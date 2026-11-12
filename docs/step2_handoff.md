# Step 2 handoff — 2026-11-12

**Code preparation complete; no experimental runs yet.** Read both current
project-context documents and the Step 1 code/inspection. Work remained on
`dev`; no commits, branch switches, merges or pushes were made. `main`, sibling
project-context files and `testenv.py` were untouched.

## Actual files and architecture

Modified: `README.md`, `configs/experiment.yaml`, `requirements.txt`,
`pyproject.toml`, `src/highway_rl/environment.py`.

Added:

```text
docs/
  technical_execution_guide.md
  step2_handoff.md
src/highway_rl/
  config.py
  safety.py
  rewards.py
  metrics.py
  train.py
  evaluate.py
  results.py
  plots.py
tests/
  conftest.py
  test_config.py
  test_safety.py
  test_rewards.py
  test_metrics.py
  test_results.py
  test_plots.py
  test_pipeline.py
  test_integration_deferred.py
```

Configuration validation owns approvals, seed separation and fixed controls.
The complete native environment config is preserved; M0 remains the native
class/reward. Safety arithmetic and the proposed gated physical-state adapter
are shared by additive-reward interfaces and post-policy-step metrics. PPO
orchestration uses Monitor, actual-step callbacks, exclusive run directories,
final-step weights and manifests. Common deterministic evaluation uses paired
scenario seeds and the native environment for every policy. Typed CSV/JSON
storage, trained-seed-first aggregation, compact tables and saved-data-only
plots are implemented. No unused result directory was created.

The original `tests/test_environment.py`, historical Step 1 docs, package
`__init__.py` and `.gitignore` remain unchanged. Deferred simulator tests are
now collection-marked; they require an explicitly authorized config plus
`--run-simulation`. New unit tests prohibit real simulator reset/step,
`gym.make` and actual PPO learning.

## Successful verification

From `highway-rl/`:

```powershell
.\.venv\Scripts\python.exe -m pytest -q tests/test_config.py tests/test_safety.py tests/test_rewards.py tests/test_metrics.py tests/test_results.py tests/test_plots.py tests/test_pipeline.py
```

**86 passed in 5.99 s.** Tests use synthetic/fake inputs only. They cover
pending/invalid config refusal; TTC/THW hand calculations and geometry gates;
additive composition without native-reward changes; post-step missing-value
denominators and lane counts; CSV/JSON round trips and provenance; no overwrites;
between-trained-seed sample SD; labeled synthetic plots; mock train/save/load,
separate validation, exact budgets, failures/cleanup and CLI authorization.

Also passed: editable local installation, `compileall -q src tests`,
`git diff --check`, and all four CLI `--help` commands. Actual train/evaluate
CLI invocations with `--all` exited **2** at the disabled execution gate.
Plotting with no results exited **2** without creating output. `results/`
does not exist. Synthetic model placeholders and plots were confined to pytest
temporary directories; none represent trained weights or empirical findings.

**Intentionally not executed:** all 19 existing Step 1 real environment tests;
new simulator integration, native/safety reward equivalence, SB3 `check_env`,
real PPO construction/learning/checkpoint reload/prediction, paired real
evaluation, timing benchmark, full matrix, held-out final evaluation, rendering
and video. Test code exists for native/SB3 compatibility, approved short
train/reload/paired evaluation and future M1/M2 reward diagnostics. Code existence
is not evidence those real checks pass.

## Actual dependencies

Python 3.10.11; HighwayEnv 1.12.1; Gymnasium 1.4.0; existing PyTorch 2.14.1
(runtime **2.14.1+cpu**, CUDA unavailable); SB3 **2.9.2**; NumPy 1.26.4;
pandas 2.3.3; matplotlib 3.10.8; PyYAML 6.0.3; pytest 9.2.0; local setuptools
84.2.1. Installed only missing SB3 and the setuptools version required by the
existing torch dependency, plus the editable project. Simulator/torch versions
were not replaced. SB3's dependency bounds and imports are compatible;
real environment/algorithm compatibility remains deferred.

`pip check` reports an inherited optional-package conflict: OpenCV 4.13.0.92
requires NumPy >=2, while this project's pinned NumPy is 1.26.4. OpenCV is unused;
neither dependency was altered. The shared environment is not claimed clean.

## Execution state and outstanding decisions

`execution.authorized: false`; mode is null; real integration is unverified.
PPO/training/evaluation/geometry approval flags are false. Scientific numerical
parameters, executable PPO settings, seeds and budgets remain null. Inspected
SB3 defaults and the older full-run targets are labeled proposals, never used
as fallbacks. Validation precedes `gym.make`, whose constructor itself resets.

Still requiring approval/work:

- Physical gap/leader/lane-transition convention. The documented
  `occupied_lane_projected_rectangles_v1` proposal uses occupied lane IDs and
  heading-projected vehicle extents; it is implemented but not approved/selected.
- Literature-supported TTC/THW thresholds, penalty functions/weights/references
  and overlap/missing-value reward handling. **Penalty curves remain intentionally
  unimplemented.** Even complete YAML values cannot execute M1/M2 until a later
  authorized function implementation and validator update. Synthetic constant
  penalties are test fixtures, not scientific candidates.
- Explicit common PPO/device settings, seed lists, short-check budget/limit,
  checkpoint frequency, validation/final scenario protocol and final-step
  model-selection confirmation. Actual steps must equal an approved rollout-
  aligned budget; 200k is still provisional, not silently rounded/executed.
- Separately authorize real integration/timing checks. Only afterward approve
  equal full budgets, freeze methods and enable experiment/final execution.
- Resolve/isolate the optional inherited OpenCV dependency conflict if a fully
  clean environment is required. No rendering/video interface is implemented.

## Exact future CLI examples — not authorized now

After approvals, editable installation and replacing all placeholders:

```powershell
.\.venv\Scripts\python.exe -m highway_rl.train --config configs/experiment.yaml --treatment M0 --seed <approved-seed> --timesteps <approved-short-budget>
.\.venv\Scripts\python.exe -m highway_rl.train --config configs/experiment.yaml --all
.\.venv\Scripts\python.exe -m highway_rl.evaluate --config configs/experiment.yaml --split final --all
.\.venv\Scripts\python.exe -m highway_rl.plots --config configs/experiment.yaml
```

Tables without figures can instead use
`python -m highway_rl.results --config configs/experiment.yaml --split final`.
`plots` also exports tables; do not run both into the same existing export
directory. `--all` preflights all treatments and currently refuses M1/M2 before
starting any run. There is no execution bypass or inferred seed/budget.

See [technical_execution_guide.md](technical_execution_guide.md) for exact
future integration-test commands, gate setup, output layout, schemas, units,
missing-value/denominator conventions, method hashes and reproducibility limits.
**Next:** review/approve the measurement and run protocol, then separately
authorize the prepared real integration and short timing checks. Full experiments
are not yet verified or ready for execution.
