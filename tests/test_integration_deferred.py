"""Written for LATER authorization. Never executed as part of Step 2 or Step 3.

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
    validate_run(config, treatment, seed, purpose="evaluate")
    env = make_run_environment(config, treatment)
    try:
        env.reset(seed=seed)
        _, reward, _, _, info = env.step(1)
        parts = info["reward_components"]
        assert reward == pytest.approx(max(0, parts["native_reward"] - parts["ttc_penalty"] - parts["thw_penalty"]))
        from highway_rl.safety import sample_environment
        sample = sample_environment(env, config)
        assert sample.ttc_s == info["safety"]["ttc_s"]
        assert sample.thw_s == info["safety"]["thw_s"]
    finally:
        env.close()


def test_real_footprint_geometry_sanity(approved_config):
    from highway_env.vehicle.kinematics import Vehicle
    from highway_rl.safety import road_lane_bounds, sample_environment
    _, config, seed = approved_config
    env = make_run_environment(config, "M0")
    try:
        env.reset(seed=seed)
        native, ego = env.unwrapped, env.unwrapped.vehicle
        assert road_lane_bounds(native) == ((-2, 2), (2, 6), (6, 10), (10, 14))
        ego.position = np.array([100.0, 2.0])
        ego.heading, ego.speed = 0, 30
        lead0 = Vehicle(native.road, np.array([135.0, 0.0]), 0, 10)
        lead1 = Vehicle(native.road, np.array([115.0, 4.0]), 0, 29)
        native.road.vehicles = [ego, lead0, lead1]
        sample = sample_environment(env, config)
        assert sample.occupied_lanes == (0, 1)
        assert sample.ttc_s == pytest.approx(1.5)
        assert sample.thw_s == pytest.approx(10 / 30)
    finally:
        env.close()


def test_heldout_evaluation_of_existing_final_weights(approved_config):
    from highway_rl.config import output_root
    from highway_rl.evaluate import evaluate_run
    from highway_rl.results import EPISODE_SCHEMA, read_csv
    path, config, seed = approved_config
    if config["execution"]["mode"] != "experiment" or not config["evaluation"]["final_authorized"]:
        pytest.skip("Held-out evaluation needs separate final authorization and existing full-run weights.")
    validate_run(config, "M0", seed, purpose="evaluate", split="final")
    directory = output_root(config, path) / "runs" / "M0" / f"seed_{seed}" / "final"
    if not directory.exists():
        evaluate_run(config, path, "M0", seed, "final")
    records = read_csv(directory / "episodes.csv", EPISODE_SCHEMA)
    assert [row["scenario_seed"] for row in records] == config["evaluation"]["final_scenario_seeds"]
    assert all(row["timesteps"] == config["training"]["total_timesteps"] for row in records)


def test_report_figures_from_completed_genuine_runs(approved_config, tmp_path):
    from highway_rl.config import output_root
    from highway_rl.plots import generate_figures
    from highway_rl.results import export_aggregation, load_saved_episodes
    path, config, _ = approved_config
    if config["execution"]["mode"] != "experiment" or not config["evaluation"]["final_authorized"]:
        pytest.skip("Requires completed genuinely trained/evaluated policies after final authorization.")
    root = output_root(config, path)
    final = load_saved_episodes(root, "final", config)
    validation = load_saved_episodes(root, "validation", config)
    export_aggregation(final, tmp_path / "AUTHORIZED_REPORT_READBACK")
    assert all(path.is_file() for path in generate_figures(final, validation, tmp_path / "AUTHORIZED_FIGURE_READBACK"))
