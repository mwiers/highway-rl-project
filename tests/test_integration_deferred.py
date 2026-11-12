"""Written for LATER authorization. Never executed as part of Step 2.

Requires --run-simulation and execution.authorized=true in the selected config.
Budgets/seeds are supplied by the approved config, never invented here.
"""

import json
from pathlib import Path

import gymnasium as gym
import numpy as np
import pytest

from highway_rl.config import load_config, validate_run
from highway_rl.environment import make_run_environment

pytestmark = pytest.mark.simulation


@pytest.fixture
def approved_config(request):
    path = Path(request.config.getoption("--simulation-config"))
    config = load_config(path)
    seed = config["training"]["training_seeds"][0]
    validate_run(config, "M0", seed, purpose="evaluate")
    return path, config, seed


def test_native_equivalence_and_sb3_check_env(approved_config):
    from stable_baselines3.common.env_checker import check_env
    _, config, seed = approved_config
    env = make_run_environment(config, "M0")
    native = gym.make("highway-v0", config=config["environment"]["config"])
    try:
        observation, _ = env.reset(seed=seed)
        expected, _ = native.reset(seed=seed)
        np.testing.assert_array_equal(observation, expected)
        for action in range(5):
            left, reward, terminated, truncated, _ = env.step(action)
            right, expected_reward, expected_end, expected_limit, _ = native.step(action)
            np.testing.assert_array_equal(left, right)
            assert reward == expected_reward
            assert (terminated, truncated) == (expected_end, expected_limit)
            if terminated or truncated:
                break
        check_env(env, warn=True, skip_render_check=True)
    finally:
        env.close()
        native.close()


def test_authorized_short_train_save_reload_and_paired_evaluation(approved_config, tmp_path):
    from copy import deepcopy
    from stable_baselines3 import PPO
    from highway_rl.evaluate import evaluate_policy
    from highway_rl.results import config_hash
    from highway_rl.train import train_run
    path, original, seed = approved_config
    config = deepcopy(original)
    config["output"]["root"] = str(tmp_path / "AUTHORIZED_INTEGRATION_ONLY")
    short_budget = config["training"]["short_run_max_timesteps"]
    run = train_run(config, path, "M0", seed, timesteps=short_budget)
    manifest = json.loads((run / "manifest.json").read_text())
    model = PPO.load(run / "final_model.zip", device=config["ppo"]["device"])
    arguments = dict(treatment="M0", training_seed=seed, model_id=manifest["model_id"],
                     checkpoint_id="final", timesteps=manifest["actual_timesteps"],
                     training_config_hash=config_hash(config), split="validation")
    first = evaluate_policy(model, config, **arguments)
    repeated = evaluate_policy(model, config, **arguments)
    assert first == repeated


@pytest.mark.parametrize("treatment", ["M1", "M2"])
def test_approved_safety_reward_matches_post_transition_diagnostics(approved_config, treatment):
    _, config, seed = approved_config
    # Intentionally fails closed until approved functions are implemented.
    validate_run(config, treatment, seed, purpose="evaluate")
    env = make_run_environment(config, treatment)
    try:
        env.reset(seed=seed)
        _, reward, _, _, info = env.step(1)
        parts = info["reward_components"]
        assert reward == pytest.approx(parts["native_reward"] + parts["ttc_contribution"] + parts["thw_contribution"])
    finally:
        env.close()
