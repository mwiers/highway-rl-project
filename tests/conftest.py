"""Synthetic fixtures and hard barriers against accidental real simulation."""

from copy import deepcopy
from pathlib import Path
from types import SimpleNamespace

import gymnasium as gym
import numpy as np
import pytest
import yaml

from highway_rl.config import load_config

REPO = Path(__file__).resolve().parents[1]


def pytest_addoption(parser):
    parser.addoption("--run-simulation", action="store_true", help="Only after explicit authorization; run deferred integration checks.")
    parser.addoption("--simulation-config", default="configs/experiment.yaml")


def pytest_collection_modifyitems(config, items):
    simulations = [item for item in items if item.path.name in ("test_environment.py", "test_integration_deferred.py")]
    if not simulations:
        return
    for item in simulations:
        item.add_marker(pytest.mark.simulation)
    if not config.getoption("--run-simulation"):
        for item in simulations:
            item.add_marker(pytest.mark.skip(reason="Deferred real simulation: explicit authorization and --run-simulation required."))
    else:
        execution = load_config(config.getoption("--simulation-config")).get("execution", {})
        if execution.get("authorized") is not True or execution.get("integration_tests_authorized") is not True:
            raise pytest.UsageError("execution.authorized and integration_tests_authorized must be true before deferred simulation checks.")


@pytest.fixture(autouse=True)
def forbid_real_simulation(request, monkeypatch):
    if request.node.path.name in ("test_environment.py", "test_integration_deferred.py"):
        return
    from highway_env.envs.common.abstract import AbstractEnv
    from stable_baselines3 import PPO
    def forbidden(*args, **kwargs):
        raise AssertionError("Real simulation/training is forbidden in simulation-free unit tests.")
    monkeypatch.setattr(AbstractEnv, "reset", forbidden)
    monkeypatch.setattr(AbstractEnv, "step", forbidden)
    monkeypatch.setattr(AbstractEnv, "__init__", forbidden)
    monkeypatch.setattr(gym, "make", forbidden)
    monkeypatch.setattr(PPO, "learn", forbidden)


@pytest.fixture
def selected_config():
    return load_config(REPO / "configs/experiment.yaml")


@pytest.fixture
def pending_config(selected_config):
    """Retain Step 2 refusal coverage using an explicitly incomplete synthetic copy."""
    config = deepcopy(selected_config)
    config["training"]["training_seeds"] = None
    config["ppo"]["hyperparameters"] = None
    config["reward"]["approved"] = False
    config["reward"]["geometry"]["approved"] = False
    for name in ("ttc", "thw"):
        config["reward"][name] = dict.fromkeys(config["reward"][name])
    return config


@pytest.fixture
def synthetic_config(selected_config, tmp_path):
    """All numbers/approvals below are TEST ONLY, never experimental selections."""
    config = deepcopy(selected_config)
    config["execution"].update(authorized=True, mode="verification", verification_treatments=["M0", "M1", "M2"],
                               full_training_authorized=True)
    config["ppo"]["hyperparameters"].update(n_steps=2, batch_size=2, n_epochs=1)
    config["ppo"]["policy_kwargs"]["net_arch"] = {"pi": [4], "vf": [4]}
    config["training"].update(approved=True, training_seeds=[11, 22], total_timesteps=4,
                             short_run_max_timesteps=4, checkpoint_frequency=0)
    config["evaluation"].update(approved=True, validation_scenario_seeds=[101, 102],
                               final_scenario_seeds=[201, 202], validation_episodes=2,
                               final_episodes=2, eval_frequency=2,
                               ttc_threshold_s=3.0, thw_threshold_s=2.0)
    config["output"]["root"] = str(tmp_path / "SYNTHETIC_OUTPUT_ONLY")
    return config


@pytest.fixture
def synthetic_config_path(synthetic_config, tmp_path):
    path = tmp_path / "configs" / "SYNTHETIC_experiment.yaml"
    path.parent.mkdir()
    path.write_text(yaml.safe_dump(synthetic_config), encoding="utf-8")
    return path


def fake_vehicle(x=0.0, lane=0, target=None, speed=25.0, heading=0.0):
    return SimpleNamespace(position=np.array([x, lane * 4.0]), lane_index=("0", "1", lane),
                           target_lane_index=("0", "1", lane if target is None else target),
                           speed=speed, heading=heading, LENGTH=5.0, WIDTH=2.0,
                           on_road=True, crashed=False)


class SyntheticEnvironment(gym.Env):
    """Two canned transitions; no simulator, traffic dynamics or physics."""

    def __init__(self):
        self.action_space = gym.spaces.Discrete(5)
        self.observation_space = gym.spaces.Box(-np.inf, np.inf, (5, 5), dtype=np.float32)
        self.vehicle = fake_vehicle()
        self.road = SimpleNamespace(vehicles=[self.vehicle, fake_vehicle(x=35, speed=20)])
        lanes = [SimpleNamespace(heading=0.0, width=4.0,
                                 position=lambda longitudinal, lateral, i=i: np.array([longitudinal, 4.0 * i + lateral]))
                 for i in range(4)]
        self.road.network = SimpleNamespace(graph={"0": {"1": lanes}})
        self.time = 0.0
        self.resets = []
        self.closed = False
        self.steps = 0

    def reset(self, *, seed=None, options=None):
        self.resets.append(seed)
        self.time = 0.0
        self.action_space = gym.spaces.Discrete(5)
        return np.zeros((5, 5), dtype=np.float32), {}

    def step(self, action):
        self.time += 1
        self.steps += 1
        return np.zeros((5, 5), dtype=np.float32), 0.8, False, self.time == 2, {}

    def close(self):
        self.closed = True


class SyntheticPredictor:
    def __init__(self):
        self.predictions = []

    def predict(self, observation, deterministic):
        self.predictions.append(deterministic)
        return 1, None


def synthetic_steps(*, ttc=2.0, thw=1.0, collision=False):
    """Canned post-step CSV fields; TEST ONLY values in seconds/metres per second."""
    def row(index, ttc_value, thw_value):
        return {
            "step_index": index, "sim_time_s": float(index), "decision_interval_s": 1.0,
            "ego_speed_mps": 10.0 * index, "lane_index": "1", "action": 2,
            "collision": collision and index == 2, "terminated": collision and index == 2,
            "truncated": index == 2 and not collision,
            "ttc_s": ttc_value, "thw_s": thw_value,
            "ttc_applicable": ttc_value is not None, "thw_applicable": thw_value is not None,
            "ttc_reason": "valid" if ttc_value is not None else ("not_closing" if thw_value is not None else "no_leader"),
            "thw_reason": "valid" if thw_value is not None else "no_leader", "lane_transition": False,
            "ttc_exposure": ttc_value is not None or thw_value is not None,
            "thw_exposure": thw_value is not None, "occupied_lanes": "1",
            "native_reward": 0.8, "ttc_penalty": 0.0, "thw_penalty": 0.0,
            "final_reward": 0.8, "reward_context": "native_evaluation",
        }
    return [row(1, ttc, thw), row(2, None, 3.0 if thw is not None else None)]


def synthetic_identity(*, seed=11, scenario=201, episode=0, treatment="M0", split="final", checkpoint="final", timesteps=4):
    return {"model_id": f"SYNTHETIC_{treatment}_{seed}", "treatment": treatment,
            "training_seed": seed, "scenario_seed": scenario, "episode_id": episode,
            "evaluation_split": split, "checkpoint_id": checkpoint, "timesteps": timesteps,
            "config_version": 3, "config_hash": "SYNTHETIC_NOT_AN_EXPERIMENT", "run_kind": "synthetic",
            "method_id": "bounded_linear_ttc_thw_v1", "metric_version": "footprint_exposure_v1"}


def synthetic_episode(**kwargs):
    from highway_rl.metrics import summarize_episode
    steps = synthetic_steps(ttc=kwargs.pop("ttc", 2.0), thw=kwargs.pop("thw", 1.0), collision=kwargs.pop("collision", False))
    summary = summarize_episode(steps, initial_lane="0", start_time_s=0, ttc_threshold_s=3.0, thw_threshold_s=2.0)
    return {**synthetic_identity(**kwargs), **summary}
