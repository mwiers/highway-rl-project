"""Check moved entry points and reload policies without retraining studies."""
from contextlib import redirect_stdout, redirect_stderr
import gc
import io
import json
from pathlib import Path
import runpy
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT / "scripts"), str(ROOT / "experiments/06_pretrained_finetuning_100k/scripts")]

import numpy as np
import pandas as pd
from stable_baselines3 import DQN, PPO
import torch
from highway_rl.config import DEFAULT_CONFIG, load_config
from highway_rl.environment import make_env
from highway_rl.evaluate import rollout_episodes
from highway_rl.watch import REPORT_CONFIG
from run_report_study import completed_model


def verify():
    assert Path.cwd().resolve() == ROOT, "Run from the repository root"
    torch.set_num_threads(1)
    scripts = [
        "experiments/02_fast_ppo/scripts/run_fast_study.py",
        "experiments/03_behavior_pilots/scripts/run_behavior_pilots.py",
        "experiments/04_pretrained_baseline/scripts/fetch_pretrained.py",
        "experiments/04_pretrained_baseline/scripts/audit.py",
        "experiments/05_pretrained_finetuning_5k/scripts/review_pilot.py",
        "experiments/05_pretrained_finetuning_5k/scripts/review_repeats.py",
        "experiments/06_pretrained_finetuning_100k/scripts/run_report_study.py",
        "experiments/06_pretrained_finetuning_100k/scripts/review_report_study.py",
    ]
    saved_arguments = sys.argv
    try:
        for path in scripts:
            sys.argv = [path, "--help"]
            with redirect_stdout(io.StringIO()), redirect_stderr(io.StringIO()):
                try:
                    runpy.run_path(str(ROOT / path), run_name="__main__")
                except SystemExit as error:
                    assert error.code in (0, None), (path, error.code)
                else:
                    raise AssertionError(f"CLI did not handle --help: {path}")
    finally:
        sys.argv = saved_arguments
    print(f"CLI help checked: {len(scripts)} study entry points", flush=True)
    for config in [DEFAULT_CONFIG, REPORT_CONFIG, *ROOT.glob("experiments/*/configs/*.yaml")]:
        load_config(config)
    config = load_config(REPORT_CONFIG)
    final = ROOT / config["output_dir"]
    for reward in ("M0", "M1", "M2"):
        for seed in (0, 1, 2):
            assert completed_model(final, config, reward, seed) is not None
    print("Final runner recognizes all nine verified completed models.", flush=True)
    records = json.loads((ROOT / "experiments/_metadata/before.json").read_text())["files"]
    policies = []
    for item in records:
        if not item["after"]:
            continue
        path = ROOT / item["after"]
        if path.suffix != ".zip" or "models" not in path.parts or not path.with_suffix(".json").exists():
            continue
        meta = json.loads(path.with_suffix(".json").read_text())
        if "config" not in meta or "reward" not in meta:
            continue
        algorithm = {"DQN": DQN, "PPO": PPO}[meta.get("algorithm", "PPO")]
        model = algorithm.load(path, device="cpu")
        env = make_env(meta["config"], meta["reward"])
        try:
            observation, _ = env.reset(seed=50000)
            action = int(model.predict(observation, deterministic=True)[0])
            assert 0 <= action < 5
            assert model.num_timesteps == meta["actual_steps"], path
        finally:
            env.close()
        policies.append(str(path.relative_to(ROOT)))
        del model
        if len(policies) % 10 == 0:
            gc.collect()
    print(f"Reloaded and predicted with {len(policies)} retained local policies.", flush=True)
    state = json.loads((final / "study.json").read_text())
    index = json.loads((final / "evaluation/index.json").read_text())
    for reward in ("M0", "M1", "M2"):
        path = Path(state["runs"][f"{reward}_seed0"]["model"])
        meta = json.loads(path.with_suffix(".json").read_text())
        model = DQN.load(path, device="cpu")
        env = make_env(meta["config"], reward)
        try:
            with redirect_stdout(io.StringIO()):
                actual, = rollout_episodes(model, env, meta, config["evaluation"], 1, 50000)
        finally:
            env.close()
        expected = pd.read_csv(index[f"test/{reward}_seed0/step100000"]["csv"]).iloc[0]
        for field in ("collision", "steps", "mean_speed_mps", "duration_s", "lane_changes",
                      "min_ttc_s", "min_thw_s", "low_ttc_exposure", "low_thw_exposure",
                      "left_actions", "idle_actions", "right_actions", "faster_actions", "slower_actions"):
            if actual[field] is None:
                assert pd.isna(expected[field]), (reward, field)
            else:
                np.testing.assert_allclose(actual[field], expected[field], rtol=0, atol=1e-12,
                                           err_msg=f"{reward}: {field}")
    print("Three read-only scenario replays match the retained test rows exactly.", flush=True)
    record = dict(status="passed", cli_entry_points=len(scripts), completed_models_reused=9,
                  policies_reloaded=len(policies), policies=policies,
                  sample_replays_match_recorded_rows=3, full_study_retraining=False,
                  formal_evaluation_files_regenerated=False)
    (ROOT / "experiments/_metadata/runtime_verification.json").write_text(json.dumps(record, indent=2) + "\n")
    return record


if __name__ == "__main__":
    verify()
