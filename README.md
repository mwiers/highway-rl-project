# Highway RL

ENGR 501 project investigating whether TTC and THW reward shaping improves
highway-driving safety without substantially reducing efficiency. The planned
comparison is native reward (M0), native + TTC (M1), and native + TTC + THW (M2),
all using PPO with `MlpPolicy` under the same experimental conditions.

**No experimental runs yet.** Step 2 prepares the training/evaluation, storage,
aggregation and plotting code. Only pure/mocked tests have run in Step 2;
real simulator integration and PPO training remain unverified. Execution is
disabled by `execution.authorized: false`. M1/M2 penalty functions remain
intentionally unimplemented pending literature review and approval.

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

`configs/experiment.yaml` records the complete inspected native configuration.
Unapproved safety parameters, seeds, and executable training/evaluation budgets
are `null`; provisional planning values are labeled separately.
`config.py` validates approvals and shared controls; `environment.py` preserves
native M0 creation; `safety.py` and `rewards.py` expose gated safety interfaces;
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

Future execution uses `train --treatment M0 --seed <approved-seed> --timesteps
<approved-short-budget>`, then `train --all`, `evaluate --split final --all`,
and `plots`, each with `--config configs/experiment.yaml`. These are **not
authorized now**; see the [technical execution guide](docs/technical_execution_guide.md)
for exact PowerShell commands, required approvals, deferred tests and schemas.

See [the inspected baseline and package versions](docs/baseline_environment.md)
and the [Step 1](docs/step1_handoff.md) / [Step 2](docs/step2_handoff.md) handoffs.
Project guidance remains in the sibling `../project-context/` directory. The
existing `../testenv.py` human-rendered, three-lane random demo is preserved;
its lane override is separate from the four-lane experimental baseline.
