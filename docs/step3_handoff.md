# Step 3 handoff — 2026-11-12

**Implementation ready for authorized real integration testing.** This is not
a fully validated experimental pipeline. No real environment was constructed,
reset or stepped, no real PPO optimization ran, and no empirical data, trained
weights, driving video or genuine report figures were generated. `results/`
was absent at the start and remains absent.

## Authority, Git and exact files

Applied the latest `CODEX_FINAL_TECHNICAL_HANDOFF.md` over earlier pending
scientific decisions; execution restrictions remain in force. Branch stayed
`dev`, with an initially clean tree. Changes are uncommitted; no branch switch,
commit, merge or push occurred. `main` and sibling project-context files were
not modified.

Added: `docs/step3_handoff.md`.

Modified:

```text
README.md
configs/experiment.yaml
docs/technical_execution_guide.md
src/highway_rl/config.py
src/highway_rl/environment.py
src/highway_rl/safety.py
src/highway_rl/rewards.py
src/highway_rl/metrics.py
src/highway_rl/train.py
src/highway_rl/evaluate.py
src/highway_rl/results.py
src/highway_rl/plots.py
tests/conftest.py
tests/test_config.py
tests/test_safety.py
tests/test_rewards.py
tests/test_metrics.py
tests/test_results.py
tests/test_plots.py
tests/test_pipeline.py
tests/test_environment.py
tests/test_integration_deferred.py
```

Preserved architecture and native environment configuration. Earlier behavioral
test coverage remains; assertions superseded by selected parameters, footprint
geometry, overlap and denominator rules were updated, not discarded. The real
test files were edited only and **not run**. Historical Step 1/2 handoffs,
baseline inspection, requirements, pyproject, `.gitignore`, package initializer
and sibling `testenv.py` remain untouched.

## Selected implementation — Tables A–C

Config/schema **3**; reward method **bounded_linear_ttc_thw_v1**; metrics
**footprint_exposure_v1**. One YAML source, with version/hash/reference snapshots.

```text
g(x;T) = clip(1-x/T, 0, 1) for finite x>=0; unavailable -> zero penalty
M0 = native R0, unchanged (including native normalization/on-road handling)
M1 = max(0, R0 - 0.25*g(TTC;2.0 s))
M2 = max(0, R0 - 0.25*g(TTC;2.0 s) - 0.10*g(THW;3.0 s))
```

M1/M2 override only the native reward hook, calling the installed baseline
implementation exactly once on the same post-action state as measurement.
Diagnostics expose native reward, positive penalties, pre-floor and final
reward plus statuses. No policy features, native terms or dynamics changed.

| Setting | Implemented selection |
|---|---|
| TTC reward onset / evaluation threshold | 2.0 s / strictly <1.5 s |
| THW reward onset / evaluation threshold | 3.0 s / strictly <3.0 s |
| TTC / THW weights; shape; floor | 0.25 / 0.10; bounded linear; zero floor for M1/M2 only |
| Geometry / samples | footprint-shared lanes and projected rectangles; post-step 1 Hz |
| PPO / policy | SB3 2.9.2; MlpPolicy, separate actor/critic [64,64], Tanh |
| Learning rate / rollout / batch / epochs | 0.0003 / 2048 / 64 / 10 |
| Gamma / GAE lambda / clip range | 0.99 / 0.95 / 0.20 |
| Environments / device / selection | 1 / cpu / final training step |
| Training seeds / common selected budget | [11,22,33] per treatment / 204800 steps |
| Validation | every 20480 actual steps; 20 scenarios, seeds 1000–1019 |
| Held-out final | 100 scenarios/policy, seeds 2000–2099; deterministic |
| Short-check limit / recovery files | Prompter selected 2048 steps / final weights only |

All remaining SB3 defaults are explicitly recorded in YAML and converted to
the inspected library types. The full budget is selected but still subject to
post-pilot Prompter approval; it has not been executed or timed.

Threshold references: [R1 Albarella et al.](https://doi.org/10.3390/en16083490)
for the selected TTC onset (different architecture/form),
[R2 FHWA SSAM](https://www.fhwa.dot.gov/publications/research/safety/08050/)
for the 1.5-s proxy, and
[R3 ICBC](https://www.icbc.com/road-safety/crashes-happen/high-risk-driving)
for the 3-s highway gap. Weights, linear shape and reward floor are **engineering
choices**, not literature-derived coefficients or optimality claims.
[R4 Vogel](https://doi.org/10.1016/S0001-4575(02)00022-2),
[R5 PPO](https://arxiv.org/abs/1707.06347) and
[R6 SB3](https://jmlr.org/papers/v22/20-1364.html) remain in config provenance.

## Metric reconciliation and validity limits

Section 4's footprint rules supersede the old unapproved index-only adapter:
inspect every ego-occupied lane using actual heading-projected x/y extents,
select nearest projected clear-gap leaders per shared lane, and minimize TTC
and THW independently. Runtime reads actual native lane bounds. Leading-center
eligibility is retained from Step 2; target lane never selects leaders. A lane
needs positive footprint area overlap; boundary-only tangency does not straddle.
These are explicit longitudinal surrogates, not arbitrary lateral collision
prediction. Real geometric verification is deferred.

Prompter clarified **overlap TTC=0 even without closing**; stationary/nonpositive
ego-speed THW stays unavailable. Otherwise positive-gap non-closing TTC is null,
status `not_closing`, neutral reward penalty, **but included in TTC exposure**.
No-leader/invalid geometry does not enter exposure. THW exposure requires a
leader, valid geometry and positive forward ego speed. Zero denominators are
NA. Numeric finite counts/minima remain distinct from exposure counts. Status
counts and coverage persist through step/episode/seed/treatment exports.

Schema 3 appends method IDs, footprint, exposure and reward diagnostic fields;
old schema-2 denominators cannot be silently reinterpreted. No genuine old data
needed migration. Evaluation is native/unshaped for every trained treatment;
its reward columns are explicitly `native_evaluation`, with zero shaping terms.
Actual shaped diagnostics are supplied by training hook info/Monitor.

Statistics estimate each trained policy first, then treatment mean ± sample SD
over training seeds. Missing minima/seed estimates retain NA and available n;
non-closing-only TTC has zero low-exposure fraction but no finite minimum.
Report CLIs require the complete selected treatment/seed/scenario matrix and
common budget. Three saved-data-only figures and compact tables include units,
thresholds, sample counts and aggregation labels. Limitations: 1-Hz sampling,
longitudinal approximation, three training seeds and unbenchmarked CPU cost.

## Verification actually completed

From `highway-rl/`:

```powershell
.\.venv\Scripts\python.exe -m pytest -q tests/test_config.py tests/test_safety.py tests/test_rewards.py tests/test_metrics.py tests/test_results.py tests/test_plots.py tests/test_pipeline.py
```

**133 passed in 8.24 s; zero skipped in this targeted run.** No simulator-backed
files were invoked. Tests prohibit native construction/reset/step and real PPO
learning. Coverage includes selected config completeness for all treatments,
invalid settings/references, penalty values and clipping, single native-hook
call at a fake boundary, straddling/length/heading/nearest-gap cases, overlap,
missing statuses/exposure, schema round trips, trained-seed SD, synthetic plots,
20480-step scheduling, nine independent mock policies, failure cleanup, paired
seeds, final-step saves, no overwrites and replay authorization.

Also passed: imports, `compileall -q src tests`, `git diff --check`, four CLI
help commands and direct completeness checks returning 204800 for M0/M1/M2.
Actual disabled train/evaluate/replay CLI commands exit **2** before simulator
construction. Plotting empty input exits **2** without making `results/`.

Unchanged inspected versions: Python 3.10.11; HighwayEnv 1.12.1; Gymnasium
1.4.0; SB3 2.9.2; torch 2.14.1+cpu (metadata 2.14.1); NumPy 1.26.4; pandas
2.3.3; matplotlib 3.10.8; PyYAML 6.0.3; pytest 9.2.0. No installation/upgrade
was needed. `pip check` still exits 1 for inherited unused OpenCV 4.13.0.92's
NumPy>=2 requirement. No core package was changed to silence it. FHWA/ICBC
primary pages were checked; R1 publisher access returned 403, so its onset
attribution is carried from the Prompter's supplied reference.

**Not verified on real HighwayEnv/SB3:** native equivalence after these changes,
footprint/geometric sanity, applied M1/M2 diagnostics, check_env, actual PPO
construction/optimization/checkpoint reload/prediction, paired real validation/
final evaluation, wall-time feasibility, real report inputs, or human replay.
Deferred tests cover these paths, including genuine saved-result plotting;
they have not passed merely because they exist. No video encoder was added.

## Prompter decision / authorization register

Resolved by explicit replies in this session: overlap overrides non-closing
TTC; stationary THW remains unavailable; future short budget is 2048; save
final-step weights only. These answers did **not** authorize execution.

Remaining sequence:

1. **Authorize M0 real integration/timing separately?** Recommended next action:
   only the prepared M0 compatibility/geometry checks and selected 2048-step
   pilot. Otherwise leave every execution flag disabled, as now.
2. After reviewing M0, separately authorize M1/M2 short diagnostics. Any actual
   coordinate/library mismatch must return to the Prompter, not trigger silent
   changes to environment, rewards or observations.
3. After measured CPU cost, approve the same 204800-step budget for all nine
   policies, or approve a uniformly smaller rollout-aligned revision. Then
   freeze methods and explicitly authorize full training.
4. After models exist, separately authorize held-out final evaluation and any
   selected replay. Final scenarios never tune reward parameters.
5. Optional, nonblocking: leave unused OpenCV untouched (recommended), or approve
   isolating/repairing that optional environment conflict if required later.

There are no remaining unimplemented selected reward formulas or unresolved
scientific values blocking coding. Real compatibility, timing and execution
permission remain deliberately outstanding.

## Exact future operation and output protection

Setup and targeted test commands are in the [execution guide](technical_execution_guide.md).
Current `execution.authorized=false`, mode=null, verification_treatments=[],
integration_tests_authorized=false, integration_verified=false,
full_training_authorized=false, replay_authorized=false; final_authorized and
protocol_frozen are also false. Scientific approval flags do not bypass these.

Only after the corresponding later Prompter authorizations/flag changes:

```powershell
.\.venv\Scripts\python.exe -m pytest -q tests/test_integration_deferred.py --run-simulation -k "native_equivalence or real_footprint"
.\.venv\Scripts\python.exe -m highway_rl.train --config configs/experiment.yaml --treatment M0 --seed 11 --timesteps 2048
.\.venv\Scripts\python.exe -m pytest -q tests/test_integration_deferred.py --run-simulation -k approved_safety_reward
.\.venv\Scripts\python.exe -m highway_rl.train --config configs/experiment.yaml --all
.\.venv\Scripts\python.exe -m highway_rl.evaluate --config configs/experiment.yaml --split final --all
.\.venv\Scripts\python.exe -m highway_rl.plots --config configs/experiment.yaml
# Alternative tables-only export; do not collide with plots' tables:
.\.venv\Scripts\python.exe -m highway_rl.results --config configs/experiment.yaml --split final
# Optional human replay, separately authorized; no recording:
.\.venv\Scripts\python.exe -m highway_rl.evaluate --config configs/experiment.yaml --split validation --treatment M0 --seed 11 --replay --scenario-seed 1000
```

Pilot outputs go to `results/verification/<treatment>/seed_<id>/`; full outputs
to `results/runs/<treatment>/seed_<id>/`, including exact snapshots/manifests,
final_model.zip, Monitor/SB3 logs and isolated validation/final CSVs. Reports go
to `results/summaries/final/` and `results/figures/`. These paths do not exist
yet. Runs/exports are exclusively created; retries require an explicitly new
root, and reports never silently overwrite. Manifests record actual steps,
source commit/dirty status, references, versions, CPU/device, timestamps/errors
and seed provenance. No synthetic test artifact was written to real results.
