# Technical execution guide — Step 3

**No experimental runs yet.** Implementation is ready for separately authorized
real integration testing; real HighwayEnv/SB3 behavior remains unverified.
The latest authority is the Prompter's
CODEX_FINAL_TECHNICAL_HANDOFF.md (2026-11-12), followed by the three explicit
Prompter answers recorded in the Step 3 handoff. Earlier handoffs are historical.

## Safe setup and checks

PowerShell from highway-rl/:

~~~powershell
python -m venv --system-site-packages .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m pip install --no-build-isolation --no-deps -e .
.\.venv\Scripts\python.exe -m pytest -q tests/test_config.py tests/test_safety.py tests/test_rewards.py tests/test_metrics.py tests/test_results.py tests/test_plots.py tests/test_pipeline.py
.\.venv\Scripts\python.exe -m compileall -q src tests
git diff --check
~~~

Do not run an unrestricted simulator-backed suite now. The targeted tests use
fake vehicles, canned transitions and mocked PPO. Their autouse fixture blocks
actual HighwayEnv construction/reset/step, gym.make and real PPO learning.
Synthetic outputs stay under temporary directories, labeled SYNTHETIC.
The real test files were updated but not executed.

Inspected versions remain Python 3.10.11, HighwayEnv 1.12.1, Gymnasium 1.4.0,
SB3 2.9.2, PyTorch 2.14.1+cpu (metadata 2.14.1), NumPy 1.26.4, pandas 2.3.3,
matplotlib 3.10.8, PyYAML 6.0.3 and pytest 9.2.0. No package was replaced in
Step 3. SB3 dependency bounds and imports match this stack; that does not
establish simulator integration compatibility.

The inherited optional opencv-python 4.13.0.92 requires NumPy >=2, so pip check
is not clean. OpenCV is unused; NumPy/HighwayEnv/PyTorch were not changed to
silence that conflict. Human replay uses existing pygame; video encoding is
not implemented and needs no new dependency in this assignment.

## Selected method and parameters

Config/schema version: **3**. Method: **bounded_linear_ttc_thw_v1**.
Metric version: **footprint_exposure_v1**. The YAML is the single parameter
source; manifests snapshot it with SHA-256 hashes and references R1–R6.

Let g(t;T)=clip(1-t/T,0,1) for a finite nonnegative time; unavailable times give
zero penalty.

~~~text
M0: R0 = exact installed native HighwayEnv reward (no new clipping)
M1: max(0, R0 - 0.25*g(TTC;2.0 s))
M2: max(0, R0 - 0.25*g(TTC;2.0 s) - 0.10*g(THW;3.0 s))
~~~

M1/M2 use a narrow native reward-hook override. It calls the installed
super()._reward exactly once, measures the same post-transition state as
evaluation and exposes native_reward, ttc_penalty, thw_penalty, unclipped_reward,
final_reward and safety statuses through info. No native equation is copied.
The observation/action spaces, normalization, off-road multiplication,
termination/truncation and traffic remain native. M0 instantiates the native
class. The Step 2 wrapper remains available for its synthetic composition tests;
production M1/M2 use the reward hook.

| Setting | Selected |
|---|---|
| Reward TTC onset / weight | 2.0 s / 0.25 |
| Reward THW onset / weight | 3.0 s / 0.10 |
| Evaluation low TTC / THW | strictly <1.5 s / <3.0 s |
| PPO / policy / device / environments | SB3 2.9.2 / MlpPolicy / cpu / 1 |
| Actor / critic hidden layers | separate [64,64] / [64,64], Tanh |
| Learning rate / rollout / batch / epochs | 0.0003 / 2048 / 64 / 10 |
| Gamma / GAE lambda / clip range | 0.99 / 0.95 / 0.20 |
| Training seeds | [11,22,33] for each of M0/M1/M2 |
| Selected full budget | 204800 per policy (100 rollouts), pending post-pilot execution approval |
| Validation | every 20480 collected environment steps; 20 episodes, seeds 1000–1019 |
| Held-out final | 100 episodes/policy, seeds 2000–2099; deterministic actions |
| Model selection / recovery files | final-step weights only / no interim model files |
| Future short-check limit | 2048 steps (one rollout), explicitly selected by Prompter |

Remaining SB3 defaults were inspected and recorded explicitly: Adam with
eps=1e-5 and orthogonal initialization; entropy 0, value loss coefficient 0.5,
max gradient norm 0.5, normalized advantages, no value clipping/target KL/gSDE,
stats window 100, default rollout buffer, no TensorBoard, verbose 0.
FlattenExtractor, shared feature extraction and remaining policy switches are
explicit in YAML. No treatment-specific architecture or optimizer settings.
None values here mean explicitly selected native defaults, not undecided science.

Intermediate validation runs on a separate unshaped native environment using
the policy available at that collected-step boundary. Final validation runs
after the last optimizer update. Nine intermediate validations plus final
validation give ten checkpoints for a full policy; no best-shaped-return
selection occurs. Requested/actual steps must match exactly; no rounding.

## Geometry, statuses and exposure

The selected occupied_lane_projected_rectangles_v1 implementation now follows
the latest footprint rules, superseding the unapproved Step 2 index-only
proposal. Runtime lane bands come from the actual native StraightLane network;
the adapter refuses an unsupported road coordinate frame.

Project both rectangle extents:
hx=(abs(cos heading)*LENGTH+abs(sin heading)*WIDTH)/2 and
hy=(abs(sin heading)*LENGTH+abs(cos heading)*WIDTH)/2.
A lane is occupied when the lateral projected interval has positive overlap
with the lane interior. Boundary-only tangency is not area occupancy. During
straddling, inspect both lanes, including vehicles whose own footprints cross
lane boundaries. Target-lane commands and truncated policy observations do not
select leaders.

Retain the Step 2 leading-center eligibility rule: another vehicle's center is
at or ahead of ego's along the native x-axis. Within each footprint-shared lane,
rank eligible leaders by projected rear-bumper minus ego-front clearance,
not center distance. Select minimum finite TTC and minimum valid THW across
the per-lane nearest leaders independently; these may refer to different
vehicles. Negative clearances clamp to zero. This is a longitudinal surrogate,
not a swept-polygon prediction of every lateral or rear collision.

Positive-gap TTC is d/(ego_vx-lead_vx) only when closing. Positive-gap THW is
d/ego_vx only when ego_vx>0. Prompter clarification gives **TTC=0 at contact/
overlap regardless of closing speed**. THW=0 at overlap only for positive ego
forward speed; otherwise THW remains unavailable/stationary. Missing values
are Python None, CSV blank and JSON null; never numeric infinity.

Status values: valid, overlap, no_leader, not_closing, stationary,
invalid_geometry, invalid_gap, invalid_speed, invalid_arithmetic. Invalid
measurements do not become risk-free numeric samples. Each sample supplies
separate finite-value flags and exposure-opportunity flags:

- TTC denominator: eligible leader plus valid geometry, including positive-gap
  not_closing states as non-conflicts even though their numeric TTC is missing.
- THW denominator: eligible leader, valid geometry and positive ego forward speed.
- Numerator: finite margin strictly below its common evaluation threshold.
- Zero exposure denominator: null/NA, never zero. All-nonclosing eligible TTC
  yields fraction 0 with a missing minimum; no-leader-only TTC yields NA.

These are sampled-state exposure fractions, not independent conflict events.
State metrics sample once after each 1-Hz policy decision, including the final
transition once; never count the reset sample or mix in 15-Hz physics frames.
Collision comes from actual crashed state, not termination or low reward.
Mean speed uses physical ego vx in m/s at those fixed-interval samples.
Duration is elapsed simulator seconds. Lane changes count realized native
occupied lane_index transitions from the reset lane; a crossing and return
count twice. Footprint occupied_lanes and straddling are logged separately.

## Gates and future authorization sequence

Scientific completeness is separate from execution permission.
validate_completeness checks all selected settings for each treatment without
constructing a simulator. All three pass. The checked-in config retains:

~~~yaml
execution:
  authorized: false
  mode: null
  integration_verified: false
  integration_tests_authorized: false
  verification_treatments: []
  full_training_authorized: false
  replay_authorized: false
evaluation:
  protocol_frozen: false
  final_authorized: false
~~~

Scientific approved flags indicate decisions selected by the handoff; they
are not execution grants. Real CLIs validate permission before model loading,
file creation or simulator construction. This placement matters because native
HighwayEnv construction itself calls reset. There is no CLI bypass.

1. Prompter reviews Step 3, then separately authorizes M0 real integration/
   timing. Only then enable authorized, mode=verification and
   verification_treatments=[M0]; use --timesteps 2048. Real pytest checks also
   require integration_tests_authorized=true and --run-simulation.
2. After review, separately allow M1/M2 diagnostics by extending that treatment
   list and selecting only the relevant deferred tests. None have run yet.
3. Review observed CPU timing/compatibility; approve the same full budget for
   all treatments or explicitly revise it uniformly to a rollout-aligned value.
   Freeze methods, confirm integration_verified, set mode=experiment and
   full_training_authorized. The selected 204800 budget is not itself permission.
4. Only after genuine completed models exist, authorize final held-out
   evaluation with final_authorized=true; never use those scenarios to tune.
5. Replay requires a separate replay_authorized flag. It uses the same native
   environment and approved scenario list; no new dataset is produced.

## Exact future commands — DO NOT EXECUTE NOW

The following read-only command is safe **now**, without enabling execution:

~~~powershell
.\.venv\Scripts\python.exe -m highway_rl.evaluate --config configs/experiment.yaml --split final --all --check
~~~

It validates scientific completeness and every required full-run artifact,
reporting all missing/invalid models and occupied destinations. It never loads
a policy, constructs an environment, creates files or changes permissions.
Exit 2 means artifacts are missing/inconsistent; exit 0 means the artifacts
pass preflight, not that simulation is authorized. Short verification policies
are never accepted as full-budget final-test policies. No models exist yet.

Real evaluation preflights the entire requested matrix before loading the first
policy or consuming any held-out scenario. Checks cover treatment/seed identity,
completed status, final-step selection, exact common budget, config snapshot and
method hashes, nonempty weight file and its saved SHA-256. After loading, the
model's own timestep count must match the manifest. Report loading also checks
the current method hash and common evaluation thresholds. Existing outputs are
refused before any evaluation begins.

After the corresponding approvals/flag changes above, from highway-rl/:

~~~powershell
# M0 compatibility/geometric checks, then selected one-rollout training check:
.\.venv\Scripts\python.exe -m pytest -q tests/test_integration_deferred.py --run-simulation -k "native_equivalence or real_footprint"
.\.venv\Scripts\python.exe -m highway_rl.train --config configs/experiment.yaml --treatment M0 --seed 11 --timesteps 2048

# Optional explicitly authorized real train/save/reload/paired-validation test:
.\.venv\Scripts\python.exe -m pytest -q tests/test_integration_deferred.py --run-simulation -k authorized_short

# M1/M2 diagnostics only after those treatments are authorized for verification:
.\.venv\Scripts\python.exe -m pytest -q tests/test_integration_deferred.py --run-simulation -k approved_safety_reward

# Full nine policies only after timing review, budget approval and protocol freeze:
.\.venv\Scripts\python.exe -m highway_rl.train --config configs/experiment.yaml --all

# Held-out final evaluation only with its separate approval:
.\.venv\Scripts\python.exe -m highway_rl.evaluate --config configs/experiment.yaml --split final --all

# Saved-data-only figures plus tables:
.\.venv\Scripts\python.exe -m highway_rl.plots --config configs/experiment.yaml

# Alternative tables-only export; do not collide with plots' summaries directory:
.\.venv\Scripts\python.exe -m highway_rl.results --config configs/experiment.yaml --split final

# Optional separately authorized human replay (no video encoding):
.\.venv\Scripts\python.exe -m highway_rl.evaluate --config configs/experiment.yaml --split validation --treatment M0 --seed 11 --replay --scenario-seed 1000
~~~

The old test_environment.py remains deferred; its pending-config assertions
were updated to the now-selected design, while its native behavioral tests
were retained. Full --all preflight checks every requested treatment/seed
before the first run. A verification --all/short-budget combination is rejected.

## Storage, reproducibility and report processing

Relative output.root is anchored at the repository containing configs/.
Each run directory is exclusively reserved, including after failure:

~~~text
results/
  verification/<treatment>/seed_<id>/   # pilot artifacts excluded from reports
  runs/<treatment>/seed_<id>/
    config_snapshot.json
    manifest.json
    final_model.zip
    training.monitor.csv
    sb3/progress.csv
    validation/step_<actual-steps>/{steps,episodes}.csv
    validation/final/{steps,episodes}.csv
    validation/replay_final/{steps,episodes}.csv   # explicit validation replay
    final/{steps,episodes}.csv
  summaries/final/{seed_level,treatment_summary,report_table}.csv
  summaries/final/report_table.md
  figures/{learning_curves,safety_comparison,safety_efficiency}.png
~~~

Each evaluation also stores its exact config and completion manifest. Errors
leave explicit failure records; incomplete runs cannot masquerade as results.
Existing runs/CSVs/models/exports are never overwritten. For a retry, explicitly
choose a new output root. Only the known run manifest is atomically updated.

Snapshots/manifests record config and method hashes, references, method/schema
versions, source commit/dirty status, Python/packages, CPU/device/hardware,
architecture/settings, exact seeds/steps, timestamps, wall time and errors.
Elapsed run time includes validation and I/O, not pure optimizer throughput.
Method hashes ignore permission/output-path/short-check-limit changes; changes
to scientific settings prevent loading a model under a different protocol.

Python/NumPy/torch/PPO use the training seed; first policy reset is seeded.
Subsequent training resets continue the simulator's seeded stream. Recreated
action samplers use SeedSequence([training_seed,reset_index]); evaluation seeds
the simulator and sampler per ordered scenario after reset. Deterministic
prediction is explicit. Pairing fixes initial scenarios, not subsequent
policy-dependent traffic. Cross-hardware bitwise reproducibility is not promised.

Schema 3 appends method_id, metric_version, footprint occupied_lanes,
ttc_exposure/thw_exposure, reward diagnostics/context and episode exposure/status
counts to the prior identifiers and metrics. Old schema-2 data cannot be
silently interpreted with the changed denominator. No genuine legacy data was
present. Keep the historical handoffs as records, not current metric definitions.

STEP_SCHEMA/EPISODE_SCHEMA in results.py define exact typed column order.
Identifiers include model/treatment/training/scenario seeds, episode/split,
checkpoint/actual timesteps, config version/hash and method/metric versions.
Steps contain physical time/speed/lane, action, collision/ending flags, TTC/THW,
finite/applicability flags, reasons, exposure flags and native/final reward plus
penalties. Evaluation is always unshaped, so its reward_context is
native_evaluation and penalties are zero; training hook info/Monitor carry
actual shaped diagnostics. No shaped return is a common safety score.

Episodes retain finite-value counts/minima and add exposure counts, low-margin
numerators and per-status sample counts (which partition all samples).
Non-closing TTC has no finite value but contributes exposure. Valid zero
overlaps remain finite minima. Status/exposure totals and coverage persist
through episode, seed and treatment outputs. Invalid/NaN/infinite values and
inconsistent counts are refused.

Aggregate each policy's episodes first. Collision fraction uses all episodes;
safety exposure fractions pool eligible samples within that policy only.
Mean episode minima omit undefined minima with explicit valid-episode counts.
Then use equal-weight trained-seed means and sample SD; missing estimates remain
NA with available-seed n, and SD is NA with fewer than two available seeds.
The final plan is n=3 trained seeds/treatment, not 300 independent trained models.
Report CLIs require the complete selected matrix and scenario lists/common budget.

Exactly three primary figures read saved data only: common validation learning
curves, safety comparison and speed/collision tradeoff. Labels state units,
thresholds, actual training steps, aggregation and sample counts. Compact tables
include mean ± seed SD, coverage and available seed counts. Limitations remain
1-Hz sampling, projected longitudinal interactions, only three training seeds,
and CPU-only feasibility awaiting the authorized pilot.

## References and attribution

[R1](https://doi.org/10.3390/en16083490): Albarella et al. (2023), TTC onset
basis selected by the Prompter; a different reward function/architecture.
[R2](https://www.fhwa.dot.gov/publications/research/safety/08050/): FHWA SSAM
manual, 1.5-s conflict screening; this project uses a simplified sampled-state
proxy and does not implement full SSAM.
[R3](https://www.icbc.com/road-safety/crashes-happen/high-risk-driving):
ICBC 3-s highway following-gap guidance.
[R4](https://doi.org/10.1016/S0001-4575(02)00022-2): Vogel (2003), headway/TTC
context.
[R5](https://arxiv.org/abs/1707.06347): PPO.
[R6](https://jmlr.org/papers/v22/20-1364.html): SB3.

Linear shape, weights 0.25/0.10 and zero reward floor are project engineering
choices, not literature-derived coefficients or experimentally optimal claims.
FHWA/ICBC primary pages were checked; R1's publisher endpoint denied automated
access, so its threshold attribution is carried from the Prompter's handoff.
