"""Protect the native baseline and Gymnasium interface; no model training.

Seeds here are test fixtures only, not experimental training/evaluation seeds.
Shortened or traffic-free cases are isolated tests, never experiment settings.
"""

from pathlib import Path

import gymnasium as gym
import numpy as np
import pytest
from highway_env.envs.highway_env import HighwayEnv

from highway_rl.environment import create_environment, load_experiment_config


CONFIG_PATH = Path(__file__).resolve().parents[1] / "configs" / "experiment.yaml"
ACTION_LABELS = {0: "LANE_LEFT", 1: "IDLE", 2: "LANE_RIGHT", 3: "FASTER", 4: "SLOWER"}


@pytest.fixture
def env():
    environment = create_environment(CONFIG_PATH)
    try:
        yield environment
    finally:
        environment.close()


def assert_valid_observation(env, observation):
    assert observation.shape == (5, 5)
    assert observation.dtype == np.float32
    assert env.observation_space.contains(observation)
    assert np.isfinite(observation).all()
    assert (np.abs(observation) <= 1).all()
    assert observation[0, 0] == 1  # First row is the ego vehicle.


def test_config_preserves_all_installed_native_defaults(env):
    config = load_experiment_config(CONFIG_PATH)
    assert config["environment"]["config"] == HighwayEnv.default_config()
    assert type(env.unwrapped) is HighwayEnv
    native = gym.make("highway-v0")
    try:
        assert env.unwrapped.config == native.unwrapped.config
    finally:
        native.close()
    assert config["training"]["seeds"] is None
    assert config["training"]["total_timesteps"] == 204800
    for measure in ("ttc", "thw"):
        assert config["reward"][measure]["shape"] == "bounded_linear"
        assert config["reward"][measure]["threshold_s"] > 0


def test_reset_spaces_traffic_and_info(env):
    observation, info = env.reset(seed=123)
    assert isinstance(env.observation_space, gym.spaces.Box)
    assert isinstance(env.action_space, gym.spaces.Discrete)
    assert env.action_space.n == 5
    assert env.unwrapped.action_type.actions == ACTION_LABELS
    assert_valid_observation(env, observation)
    assert len(env.unwrapped.road.vehicles) == 51
    assert len(env.unwrapped.controlled_vehicles) == 1
    assert info["speed"] == 25
    assert not info["crashed"]
    assert set(info["rewards"]) == {
        "collision_reward", "right_lane_reward", "high_speed_reward", "on_road_reward"
    }
    assert 1 in env.unwrapped.get_available_actions()  # IDLE is always available.
    assert all(env.action_space.contains(a) for a in env.unwrapped.get_available_actions())
    assert not env.action_space.contains(-1)
    assert not env.action_space.contains(5)


@pytest.mark.parametrize("action", ACTION_LABELS)
def test_each_discrete_action_steps_with_finite_native_reward(env, action):
    env.reset(seed=123)
    observation, reward, terminated, truncated, info = env.step(action)
    assert_valid_observation(env, observation)
    assert np.isfinite(reward)
    assert 0 <= reward <= 1
    assert isinstance(terminated, (bool, np.bool_))
    assert isinstance(truncated, (bool, np.bool_))
    assert info["action"] == action
    assert env.unwrapped.time == pytest.approx(1)
    assert env.unwrapped.steps == 15  # Simulation ticks per policy decision.


def test_seeded_random_rollout_matches_native_baseline(env):
    native = gym.make("highway-v0")
    try:
        observation, _ = env.reset(seed=321)
        native_observation, _ = native.reset(seed=321)
        np.testing.assert_array_equal(observation, native_observation)
        env.action_space.seed(654)
        for _ in range(12):
            action = int(env.action_space.sample())
            observation, reward, terminated, truncated, info = env.step(action)
            expected_obs, expected_reward, expected_end, expected_limit, expected_info = native.step(action)
            assert_valid_observation(env, observation)
            np.testing.assert_array_equal(observation, expected_obs)
            assert reward == expected_reward
            assert (terminated, truncated) == (expected_end, expected_limit)
            assert info == expected_info
            ego = env.unwrapped.vehicle
            speed_term = np.clip((ego.speed * np.cos(ego.heading) - 20) / 10, 0, 1)
            lane_term = ego.target_lane_index[2] / 3
            raw_reward = -float(ego.crashed) + 0.1 * lane_term + 0.4 * speed_term
            assert reward == pytest.approx((raw_reward + 1) / 1.5 * float(ego.on_road))
            if terminated or truncated:
                break
    finally:
        native.close()


@pytest.mark.parametrize(
    "lane,speed,crashed,expected",
    [
        (0, 20, False, 1 / 1.5),
        (0, 25, False, 1.2 / 1.5),
        (0, 30, False, 1.4 / 1.5),
        (3, 30, False, 1.0),
        (3, 40, False, 1.0),  # Speed contribution clips at 30 m/s.
        (0, 10, False, 1 / 1.5),
        (0, 30, True, 0.4 / 1.5),  # A collision does not necessarily yield zero.
    ],
)
def test_reward_at_hand_checked_states(env, lane, speed, crashed, expected):
    env.reset(seed=123)
    ego = env.unwrapped.vehicle
    ego.lane_index = ("0", "1", lane)
    ego.target_lane_index = ego.lane_index
    ego.lane = env.unwrapped.road.network.get_lane(ego.lane_index)
    ego.position = ego.lane.position(100, 0)
    ego.heading = 0
    ego.speed = speed
    ego.crashed = crashed
    assert env.unwrapped._reward(1) == pytest.approx(expected)


def test_repeat_seed_reproduces_all_traffic_and_action_sequence(env):
    observation, _ = env.reset(seed=789)
    state = np.array([np.r_[v.position, v.speed, v.heading] for v in env.unwrapped.road.vehicles])
    # Gymnasium reset(seed) does not seed the action sampler. Seed it separately,
    # after reset because HighwayEnv recreates the action space during reset.
    env.action_space.seed(456)
    actions = [env.action_space.sample() for _ in range(8)]
    repeated, _ = env.reset(seed=789)
    repeated_state = np.array([np.r_[v.position, v.speed, v.heading] for v in env.unwrapped.road.vehicles])
    env.action_space.seed(456)
    assert actions == [env.action_space.sample() for _ in range(8)]
    np.testing.assert_array_equal(observation, repeated)
    np.testing.assert_array_equal(state, repeated_state)
    env.reset(seed=790)
    different_state = np.array([np.r_[v.position, v.speed, v.heading] for v in env.unwrapped.road.vehicles])
    assert not np.array_equal(state, different_state)


def test_collision_geometry_causes_termination(env):
    env.reset(seed=123)
    ego, other = env.unwrapped.road.vehicles[:2]
    other.position = ego.position.copy()
    other.heading = ego.heading
    # Exercise the simulator collision check rather than only setting crashed.
    ego.handle_collisions(other, 0)
    assert ego.crashed and other.crashed
    _, _, terminated, truncated, info = env.step(1)
    assert terminated
    assert not truncated
    assert info["crashed"]


def test_native_duration_truncates_after_40_decisions(env):
    env.reset(seed=123)
    # Isolate time-limit behavior without changing the 40 s experiment duration.
    env.unwrapped.road.vehicles = [env.unwrapped.vehicle]
    for decision in range(1, 41):
        observation, reward, terminated, truncated, _ = env.step(1)
        assert_valid_observation(env, observation)
        assert np.isfinite(reward)
        assert not terminated
        assert bool(truncated) == (decision == 40)
    assert env.unwrapped.time == pytest.approx(40)


def test_offroad_zero_reward_does_not_terminate_by_default(env):
    env.reset(seed=123)
    ego = env.unwrapped.vehicle
    env.unwrapped.road.vehicles = [ego]
    ego.position[1] = -100
    assert not ego.on_road
    observation, reward, terminated, truncated, _ = env.step(1)
    assert_valid_observation(env, observation)
    assert reward == 0
    assert not terminated
    assert not truncated
