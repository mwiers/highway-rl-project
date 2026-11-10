# Step 1 handoff

Completed 2026-11-10. Read both sibling project-context documents. The agreed
design is one PPO/MlpPolicy algorithm with M0/M1/M2 reward treatments; rewards
are the experimental variable, with common conditions and paired evaluation
scenarios. Only the minimal foundation was authorized for this step.

## Files and final source tree

`README.md` was the repository's only pre-existing source/documentation file
and was empty; it now contains the project overview and setup/test commands.
Every other file in this tree was created in Step 1:

```text
highway-rl/
|-- .gitignore
|-- README.md                         [changed]
|-- requirements.txt
|-- pyproject.toml
|-- configs/
|   `-- experiment.yaml
|-- docs/
|   |-- baseline_environment.md
|   `-- step1_handoff.md
|-- src/
|   `-- highway_rl/
|       |-- __init__.py
|       `-- environment.py
`-- tests/
    `-- test_environment.py
```

The existing `.git/` is omitted above. A generated, ignored `.venv/` reuses the
installed simulator packages; pytest and its missing dependencies were added
there. Test caches/bytecode are also ignored. No results directories or unused
future modules were created. Neither `../testenv.py` nor either document under
`../project-context/` was changed. No commits were made.

`environment.py` provides YAML loading and native environment creation. The
config snapshots every native default, records PPO/MlpPolicy as the agreed
future algorithm, marks unapproved executable values as `null`, and separates
the context document's provisional budgets. Only M0 can currently be created.
Requirements pin the verified direct dependencies. `.gitignore` excludes
generated environments, caches, result artifacts, archives, and videos.

## Verification and observed baseline

Run from `highway-rl/`:

```powershell
.\.venv\Scripts\python.exe -m pytest -q
```

Result: **19 passed in 11.94 s**. Coverage includes the complete config's
equality to installed defaults, reset/step signatures and finite valid
observations, action IDs 0-4, hand-calculated native rewards, seeded random
rollout equality with an independent native environment, repeatable full
initial traffic and action samples, collision geometry/termination, native
40-second truncation, and off-road zero reward without default termination.
Collision/time-limit/off-road isolation manipulates test-only state; it does
not alter experimental config.

Also verified:

- `.\.venv\Scripts\python.exe -m pip install --no-index -r requirements.txt`
  succeeded; all dependencies were satisfied without changing simulator
  packages.
- Parsed the unchanged `../testenv.py` and exercised its three-lane
  configuration headlessly: valid `(5, 5)` observations, collision termination
  after 9 random actions (environment seed 987, action seed 654). The human
  rendering window itself was not launched.
- `git diff --check` passed. Git inspection used a per-command
  `safe.directory` setting for the sandbox's different user identity; no global
  Git configuration was changed.

The baseline is HighwayEnv 1.12.1 / Gymnasium 1.4.0 / Python 3.10.11: four
lanes, 50 surrounding vehicles plus one ego, `Box(-inf, inf, (5, 5), float32)`,
`Discrete(5)`, 15 Hz simulation / 1 Hz decisions, and 40 s duration.
Native reward coefficients are collision -1, target-lane preference 0.1,
and forward-speed reward 0.4 over 20-30 m/s. The weighted reward is mapped from
[-1, 0.5] to [0, 1], then multiplied by the on-road indicator. A collision
terminates; duration truncates. The default does not terminate off-road.
Exact equations, inherited settings, observation details, package/hardware
versions, seeding caveats, physical-state access, and future extension points
are in [baseline_environment.md](baseline_environment.md).

## Decisions still pending

- Installing compatible Stable-Baselines3/PyTorch for the next phase; neither
  is currently installed, so algorithm compatibility/training is unverified.
- Experimental training/scenario seed lists, PPO hyperparameters, checkpoint
  and selection rules, and full training/evaluation budgets after timing.
- Before safety implementation: literature-supported TTC/THW thresholds,
  shapes and weights, physical gap and leader definitions (including lane
  changes), undefined-value representation, and summary conventions.

No safety parameters were invented, no custom reward or safety module was
implemented, and no policy was trained.

## Single next step

After explicit student authorization, build the **minimal M0 PPO training
pipeline**: agree/install the missing RL dependencies, use the verified native
environment, choose explicit smoke-run settings and a training seed, run a
short timing/training check, and verify checkpoint save/load with deterministic
evaluation. Use that timing to inform later full-run budgets. Stop before M1/M2
reward implementation; those terms require a later literature-grounded decision.
