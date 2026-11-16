"""Small numerical checks and one short end-to-end smoke test."""

import json
from math import pi, sqrt
from pathlib import Path
from types import SimpleNamespace

import gymnasium as gym
import numpy as np
import pandas as pd
import pytest
import yaml
from stable_baselines3 import PPO

from highway_rl.config import load_config
from highway_rl.environment import make_env
from highway_rl.evaluate import main as evaluate_main
from highway_rl.plots import main as plots_main
from highway_rl.rewards import shaped_reward
from highway_rl.safety import (SafetySample, calculate_safety, measure_safety,
                               occupied_lanes, projected_extents)
from highway_rl.train import main as train_main


@pytest.mark.parametrize("gap,ego,lead,ttc,thw", [
    (20, 30, 20, 2, 2 / 3),
    (20, 20, 30, None, 1),
    (20, 20, 20, None, 1),
    (20, 0, 0, None, None),
    (0, 20, 30, 0, 0),
    (-3, 0, 0, 0, None),
    (None, 20, 10, None, None),
])
def test_safety_arithmetic(gap, ego, lead, ttc, thw):
    sample = calculate_safety(gap, ego, lead)
    assert sample.ttc_s == (pytest.approx(ttc) if ttc is not None else None)
    assert sample.thw_s == (pytest.approx(thw) if thw is not None else None)


def vehicle(x, y, speed=30, heading=0):
    return SimpleNamespace(position=np.array([x, y]), speed=speed,
                           heading=heading, LENGTH=5, WIDTH=2)


def test_footprints_and_critical_lane_leaders():
    bounds = ((-2, 2), (2, 6), (6, 10), (10, 14))
    ego = vehicle(0, 2)  # Physically straddles lanes 0 and 1.
    assert occupied_lanes(ego, bounds) == {0, 1}
    assert occupied_lanes(vehicle(0, 1), bounds) == {0}  # Boundary tangency.
    rotated = projected_extents(vehicle(0, 0, heading=pi / 4))
    assert rotated == pytest.approx((7 / (2 * sqrt(2)),) * 2)
    # Lane 0: gap 10, closing 1 => TTC 10, THW 1/3.
    # Lane 1: gap 25, closing 20 => TTC 1.25, THW 5/6.
    leaders = [vehicle(15, 0, 29), vehicle(30, 4, 10)]
    # Ignore a rear vehicle, a non-occupied lane, and a farther vehicle hidden
    # by the nearer lane-0 leader even though it has a shorter raw TTC.
    others = [vehicle(-1, 0, 0), vehicle(5, 8, 0), vehicle(20, 0, 0)]
    sample = measure_safety(ego, [ego, *leaders, *others], bounds)
    assert sample == SafetySample(1.25, 1 / 3)
    assert measure_safety(ego, [ego, vehicle(4, 0, 40)], bounds) == SafetySample(0, 0)
    assert measure_safety(ego, [ego, *others[:2]], bounds) == SafetySample(None, None)
    # Target-lane intent does not pretend that the ego already occupies it.
    centered = vehicle(0, 0)
    centered.target_lane_index = ("0", "1", 1)
    assert measure_safety(centered, [centered, vehicle(10, 4, 0)], bounds) == SafetySample(None, None)


def test_reward_formulas_and_floor():
    parameters = load_config()["rewards"]
    sample = SafetySample(1, 1.5)  # Both linear penalties are 0.5.
    assert shaped_reward(0.8, sample, "M0", parameters) == 0.8
    assert shaped_reward(0.8, sample, "M1", parameters) == pytest.approx(0.675)
    assert shaped_reward(0.8, sample, "M2", parameters) == pytest.approx(0.625)
    assert shaped_reward(0.1, SafetySample(0, 0), "M2", parameters) == 0
    assert shaped_reward(0.8, SafetySample(None, None), "M2", parameters) == 0.8
    assert shaped_reward(0.8, SafetySample(2, 3), "M2", parameters) == 0.8
    adjusted = dict(parameters, ttc_weight=0.5, thw_weight=0.2)
    assert shaped_reward(0.8, sample, "M2", adjusted) == pytest.approx(0.45)


@pytest.mark.parametrize("env_id,speed_weight", [("highway-v0", 0.4),
                                                 ("highway-fast-v0", 0.4),
                                                 ("highway-fast-v0", 0.8)])
def test_native_environment_and_fairness(env_id, speed_weight):
    config = load_config()
    config["environment"] = {"id": env_id, "high_speed_reward": speed_weight}
    native = gym.make(env_id, config={"high_speed_reward": speed_weight})
    environments = [make_env(config, reward) for reward in ("M0", "M1", "M2")]
    try:
        observation, _ = native.reset(seed=7)
        assert observation.shape == (5, 5)
        assert native.action_space.n == 5
        expected = {"lanes_count": 4, "vehicles_count": 50, "simulation_frequency": 15,
                    "policy_frequency": 1, "duration": 40}
        if env_id == "highway-fast-v0":
            expected.update(lanes_count=3, vehicles_count=20, simulation_frequency=5, duration=30)
        for key, value in expected.items():
            assert native.unwrapped.config[key] == value
        for env in environments:
            other, _ = env.reset(seed=7)
            np.testing.assert_array_equal(observation, other)
            assert env.unwrapped.config == native.unwrapped.config
        for action in (1, 2, 1, 0, 1):
            observation, baseline, terminated, truncated, _ = native.step(action)
            for reward_name, env in zip(("M0", "M1", "M2"), environments):
                other, reward, end, timeout, info = env.step(action)
                np.testing.assert_array_equal(observation, other)
                assert (end, timeout) == (terminated, truncated)
                assert info["baseline_reward"] == baseline
                assert reward == shaped_reward(baseline, SafetySample(info["ttc_s"], info["thw_s"]),
                                                reward_name, config["rewards"])
            if terminated or truncated:
                break
        assert all(v.check_collisions == (env_id == "highway-v0")
                   for v in native.unwrapped.road.vehicles[1:])
    finally:
        native.close()
        for env in environments:
            env.close()


def test_short_train_reload_evaluate_plot(tmp_path):
    output = str(tmp_path / "smoke")
    config = load_config()
    config["training"].update(n_steps=32, gamma=0.95, ent_coef=0.01)
    config_path = tmp_path / "config.yaml"
    config_path.write_text(yaml.safe_dump(config), encoding="utf-8")
    train_main(["--config", str(config_path), "--reward", "M2", "--seed", "3", "--steps", "64",
                "--rollout-steps", "64", "--output-dir", output])
    root = Path(output)
    model_path, = (root / "models").glob("*.zip")
    metadata = json.loads(model_path.with_suffix(".json").read_text())
    assert metadata["actual_steps"] == metadata["requested_steps"] == 64
    assert metadata["versions"]["highway-env"] == "1.12.1"
    model = PPO.load(model_path, device="cpu")
    assert model.gamma == 0.95 and model.ent_coef == 0.01 and model.n_steps == 64
    assert metadata["config"]["training"]["n_steps"] == 64
    assert metadata["ppo"]["gamma"] == 0.95 and metadata["ppo"]["ent_coef"] == 0.01
    assert model._n_updates > 0  # An optimizer update actually happened.
    env = make_env(load_config(), "M2")
    try:
        obs, _ = env.reset(seed=10000)
        action, _ = model.predict(obs, deterministic=True)
        assert env.action_space.contains(int(action))
        reloaded = PPO.load(model_path, device="cpu")
        assert int(reloaded.predict(obs, deterministic=True)[0]) == int(action)
    finally:
        env.close()
    monitor = pd.read_csv(root / "training" / metadata["run_id"] / "monitor.csv", comment="#")
    progress = pd.read_csv(root / "training" / metadata["run_id"] / "progress.csv")
    assert len(monitor) > 0
    assert monitor["l"].sum() <= 64
    assert progress["time/total_timesteps"].iloc[-1] == 64

    evaluate_main(["--reward", "M2", "--seed", "3", "--episodes", "2", "--output-dir", output])
    csv_path, = (root / "evaluation").glob("*_eval_*.csv")
    episodes = pd.read_csv(csv_path)
    assert list(episodes["eval_seed"]) == [10000, 10001]
    assert list(episodes["train_seed"]) == [3, 3]
    assert set(episodes["collision"]).issubset({0, 1})
    assert (episodes[["left_actions", "idle_actions", "right_actions", "faster_actions",
                      "slower_actions"]].sum(axis=1) == episodes["steps"]).all()
    for metric in ("ttc", "thw"):
        applicable = episodes[f"{metric}_applicable_states"]
        assert (applicable <= episodes["steps"]).all()
        assert (applicable >= 0).all()
        assert episodes[f"low_{metric}_exposure"].dropna().between(0, 1).all()
        assert episodes.loc[applicable == 0, f"min_{metric}_s"].isna().all()
        assert episodes.loc[applicable == 0, f"low_{metric}_exposure"].isna().all()
    np.testing.assert_allclose(episodes["duration_s"], episodes["steps"])
    plots_main(["--seed", "3", "--output-dir", output])
    summary_path, = (root / "evaluation").glob("summary_*.csv")
    summary = pd.read_csv(summary_path)
    assert summary["collision_rate"].iloc[0] == episodes["collision"].mean()
    assert summary["mean_speed_mps"].iloc[0] == pytest.approx(episodes["mean_speed_mps"].mean())
    figures = list((root / "figures").glob("*.png"))
    assert len(figures) == 3
    assert all(path.stat().st_size > 1000 for path in figures)


def test_empty_road_keeps_native_spaces():
    config = load_config()
    config["environment"] = {"id": "highway-fast-v0", "vehicles_count": 0}
    env = make_env(config)
    try:
        observation, _ = env.reset(seed=0)
        assert observation.shape == (5, 5) and env.action_space.n == 5
        assert len(env.unwrapped.road.vehicles) == 1
        _, _, _, _, info = env.step(1)
        assert info["ttc_s"] is None and info["thw_s"] is None
    finally:
        env.close()
