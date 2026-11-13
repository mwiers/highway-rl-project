# Highway RL

ENGR 501 project investigating whether TTC and THW reward shaping improves
highway-driving safety without substantially reducing efficiency. The planned
comparison is native reward (M0), native + TTC (M1), and native + TTC + THW (M2),
all using PPO with `MlpPolicy` under the same experimental conditions.

**No experimental runs yet.** Step 3 implements all three selected rewards and
the common training/evaluation/report pipeline. Only pure/mocked tests have run
in this assignment; real simulator integration and PPO training remain unverified.
`execution.authorized: false` blocks real execution.

M0 is the exact native reward. M1 subtracts a bounded linear TTC penalty
(2 s onset, weight 0.25); M2 adds the THW penalty (3 s onset, weight 0.10).
Only M1/M2 are floored at zero. Evaluation uses TTC <1.5 s and THW <3 s,
including non-closing leader states in TTC exposure. Weights/shape/floor are
engineering choices. See the guide for footprint geometry and limitations.

From `SimRepo`, run these PowerShell commands (verified with Python 3.10.11):

```powershell
cd highway-rl
python -m venv --system-site-packages .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m pip install --no-build-isolation --no-deps -e .
.\.venv\Scripts\python.exe -m pytest -q tests/test_config.py tests/test_safety.py tests/test_rewards.py tests/test_metrics.py tests/test_results.py tests/test_plots.py tests/test_pipeline.py
```

The local `.venv` reuses the already installed simulator stack; only missing
requirements are installed locally. For an isolated setup, omit
`--system-site-packages`. Activation is optional. After activation,
the same targeted command works with `pytest`. Requirements pin the inspected
runtime/test dependencies, not every transitive package. SB3 2.9.2 was added
locally; the existing PyTorch 2.14.1 CPU and simulator packages were preserved.
An existing optional OpenCV/NumPy dependency conflict is documented in the
execution guide. Avoid an unqualified integration-test run during this phase.

`configs/experiment.yaml` preserves the complete native environment and encodes
PPO/MLP [64,64], CPU, seeds [11,22,33], a selected 204800-step common budget,
20480-step validation on seeds 1000–1019, and final seeds 2000–2099. Full budget
execution still needs post-pilot approval. The Prompter selected a 2048-step
future pilot and final-step weights only; neither authorizes execution.
`config.py` validates approvals and shared controls; `environment.py` preserves
native M0 creation; `safety.py` and `rewards.py` implement shared safety/rewards;
`metrics.py`/`evaluate.py` share post-policy-step measurements; `train.py` owns
seeded PPO/checkpoints; `results.py` owns schemas/provenance/seed aggregation;
`plots.py` reads saved results only. pytest also loads `src/` directly, while the
editable install enables `python -m highway_rl.<module>` outside pytest.

Help commands are safe now:

```powershell
.\.venv\Scripts\python.exe -m highway_rl.train --help
.\.venv\Scripts\python.exe -m highway_rl.evaluate --help
.\.venv\Scripts\python.exe -m highway_rl.results --help
.\.venv\Scripts\python.exe -m highway_rl.plots --help
```

Future execution uses `train --treatment M0 --seed 11 --timesteps 2048`,
then `train --all`, `evaluate --split final --all`,
and `plots`, each with `--config configs/experiment.yaml`. These are **not
authorized now**; see the [technical execution guide](docs/technical_execution_guide.md)
for exact commands, required approvals, deferred tests and schema 3.
Optional human replay uses `evaluate --replay --scenario-seed 1000` with one
treatment/training seed and validation split, behind a separate execution gate.

Check final-test model readiness safely, without enabling execution or loading
any policy:

```powershell
.\.venv\Scripts\python.exe -m highway_rl.evaluate --config configs/experiment.yaml --split final --all --check
```

This verifies all nine full-budget final models, manifests, snapshots, weight
hashes and unused output destinations before an evaluation can start. It reports
missing models now because no real training has run. See
[final-test readiness](docs/final_test_readiness.md) for the completed verification
and exact workflow. The complete 900-episode/report path is tested with synthetic
fixtures; installed SB3 save/load/predict is tested without environment steps.

See [the inspected baseline and package versions](docs/baseline_environment.md)
and the [Step 1](docs/step1_handoff.md), [Step 2](docs/step2_handoff.md) and
[Step 3](docs/step3_handoff.md) handoffs. Step 3 supersedes earlier pending choices.
Project guidance remains in the sibling `../project-context/` directory. The
existing `../testenv.py` human-rendered, three-lane random demo is preserved;
its lane override is separate from the four-lane experimental baseline.
