# Final-test readiness

The repository now includes the complete selected final-evaluation and report
workflow. This follow-up closes artifact preflight and library-verification
gaps without running HighwayEnv, training a policy, or changing execution gates.
Branch remains `dev`; no commit, push or change to `main` was made.

Implemented checks:

- Preflight **all nine policies and all output destinations** before the first
  real evaluation. Missing/invalid later models cannot leave an unintended
  partially evaluated matrix.
- Verify completed treatment/seed identity, final-step model selection, exact
  rollout-aligned training budget, frozen scientific method, original config
  snapshot/hash and SHA-256 of the saved final weights.
- Verify a loaded policy's own timestep count against its training manifest.
  Short verification policies cannot substitute for full experiment policies.
- Bind report input to the currently selected method and common evaluation
  thresholds; retain no-overwrite behavior and the existing CSV schema.
- Add a read-only readiness command that never loads a model, simulates, writes
  artifacts or grants execution permission.

## Safe check now

From `highway-rl/` in PowerShell:

```powershell
.\.venv\Scripts\python.exe -m highway_rl.evaluate --config configs/experiment.yaml --split final --all --check
```

At present this reports missing completed models for M0/M1/M2 with training
seeds 11/22/33 and exits 2. That is an accurate artifact-status report: no real
model has been trained. It creates no `results/` directory. Once every model
and unused evaluation destination passes, it exits 0 while leaving execution
authorization unchanged.

## Verification

Run the explicitly simulation-free suite:

```powershell
.\.venv\Scripts\python.exe -m pytest -q tests/test_config.py tests/test_safety.py tests/test_rewards.py tests/test_metrics.py tests/test_results.py tests/test_plots.py tests/test_pipeline.py
```

The added tests exercise:

1. **Installed SB3**, with the selected 64/64 MLP and PPO settings: construct an
   untrained policy, save, reload and make deterministic predictions on a zero
   synthetic observation. Both reset and step are set to raise if called; the
   policy remains at zero training timesteps. Its explicitly labeled untrained
   archive exists only under pytest's temporary directory.
2. The complete public CLI workflow: nine separately mocked policies, twenty
   validation scenarios each, one hundred paired final scenarios per policy
   (**900 final episodes total**), typed CSV/JSON records, three report figures
   and tables with three training seeds / 300 episodes per treatment. Learning
   is a mock counter; states are canned; artifacts stay under a SYNTHETIC temp
   root and figures are visually labeled synthetic. No result is empirical.
3. Missing later models, changed weights/snapshots, incorrect identities/budgets,
   read-only operation with execution disabled, and refusal to use short pilots
   as final models.

Latest result: **142 passed in 14.89 s**, with no skipped tests in this targeted
run. Import/compilation and `git diff --check` also passed. The actual read-only
command reported all nine absent models without creating output or enabling
execution. Changed files are `src/highway_rl/evaluate.py`, `train.py`,
`results.py`, `tests/test_pipeline.py`, `README.md`, the execution guide and
this new readiness note. Scientific config, dependencies and simulator-backed
tests were left unchanged.

These verify library serialization and workflow wiring; they do not establish
real HighwayEnv compatibility, learning performance or CPU feasibility. The
existing deferred real tests remain available and were not executed. The
unchanged optional OpenCV/NumPy conflict remains documented in the execution
guide; no dependency or scientific setting changed here.

## Real workflow after the respective authorizations

1. Authorize and run the prepared M0 compatibility/geometry checks and selected
   2048-step pilot, then M1/M2 diagnostics. Review measured compatibility/timing.
2. Approve the shared full budget and protocol freeze, then run the nine-policy
   training command. Final-step model directories are
   `results/runs/<treatment>/seed_<id>/`, including the recorded weight hash.
3. Run the safe `--check` above. Complete any missing policies before final
   evaluation; do not replace them with random/untrained/short-run weights.
4. Separately authorize final evaluation, then execute:

```powershell
.\.venv\Scripts\python.exe -m highway_rl.evaluate --config configs/experiment.yaml --split final --all
.\.venv\Scripts\python.exe -m highway_rl.plots --config configs/experiment.yaml
```

The [execution guide](technical_execution_guide.md) supplies all gate settings
and training/integration commands. Full training/final execution remains
disabled in the checked-in YAML. Actual model files and authorized real
integration are the remaining prerequisites, not unimplemented reward or report
code. No real training, simulation, held-out evaluation or video was executed.
