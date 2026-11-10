# Highway RL

ENGR 501 project investigating whether TTC and THW reward shaping improves
highway-driving safety without substantially reducing efficiency. The planned
comparison is native reward (M0), native + TTC (M1), and native + TTC + THW (M2),
all using PPO with `MlpPolicy` under the same experimental conditions.

Step 1 is complete: a configuration-driven native `highway-v0` environment and
headless smoke tests. Training and safety reward terms are deferred.

From `SimRepo`, run these PowerShell commands (verified with Python 3.10.11):

```powershell
cd highway-rl
python -m venv --system-site-packages .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m pytest -q
```

The local `.venv` reuses the already installed simulator stack; only missing
requirements are installed locally. For an isolated setup, omit
`--system-site-packages`. Activation is optional. After activation,
`pytest -q` also works. No Stable-Baselines3 or PyTorch installation is needed
for Step 1. Requirements pin the direct runtime/test dependencies, not every
transitive package.

`configs/experiment.yaml` records the complete inspected native configuration.
Unapproved safety parameters, seeds, and executable training/evaluation budgets
are `null`; provisional planning values are labeled separately.
`src/highway_rl/environment.py` owns config loading and environment creation;
callers supply a config path and use Gymnasium `reset(seed=...)` and `step(...)`.
pytest loads `src/` through `pyproject.toml`, so tests need no editable install.

See [the inspected baseline and package versions](docs/baseline_environment.md)
and [the Step 1 handoff, file tree, and next step](docs/step1_handoff.md).
Project guidance remains in the sibling `../project-context/` directory. The
existing `../testenv.py` human-rendered, three-lane random demo is preserved;
its lane override is separate from the four-lane experimental baseline.
