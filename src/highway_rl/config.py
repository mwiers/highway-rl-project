"""Read the single experiment configuration and name output files."""

import argparse
from datetime import datetime, timezone
from pathlib import Path

import yaml

REWARDS = ("M0", "M1", "M2")
DEFAULT_CONFIG = Path(__file__).resolve().parents[2] / "experiments/01_native_ppo/configs/experiment.yaml"


def positive_int(value):
    number = int(value)
    if number <= 0:
        raise argparse.ArgumentTypeError("must be a positive integer")
    return number


def seed_value(value):
    number = int(value)
    if not 0 <= number < 2**32:
        raise argparse.ArgumentTypeError("seed must be between 0 and 2**32 - 1")
    return number


def load_config(path=DEFAULT_CONFIG):
    with Path(path).open(encoding="utf-8") as stream:
        config = yaml.safe_load(stream)
    # Check the few numerical parameters that otherwise cause misleading runs.
    for section, names in {
        "training": ("steps",),
        "evaluation": ("episodes", "ttc_threshold_s", "thw_threshold_s"),
        "rewards": ("ttc_threshold_s", "thw_threshold_s"),
    }.items():
        for name in names:
            value = config[section][name]
            if not isinstance(value, (int, float)) or not 0 < value < float("inf"):
                raise ValueError(f"{section}.{name} must be finite and positive")
    for name in ("ttc_weight", "thw_weight"):
        if not 0 <= config["rewards"][name] < float("inf"):
            raise ValueError(f"rewards.{name} must be finite and nonnegative")
    for section, name in (("training", "steps"), ("evaluation", "episodes")):
        if type(config[section][name]) is not int:
            raise ValueError(f"{section}.{name} must be an integer")
    seed_value(config["training"]["seed"])
    seed_value(config["evaluation"]["seed_start"])
    speed_weight = config.get("environment", {}).get("high_speed_reward", 0.4)
    if not isinstance(speed_weight, (int, float)) or not 0 <= speed_weight < float("inf"):
        raise ValueError("environment.high_speed_reward must be finite and nonnegative")
    training = config["training"]
    if type(training.get("n_steps", 2048)) is not int or training.get("n_steps", 2048) < 2:
        raise ValueError("training.n_steps must be an integer >= 2")
    if not 0 < training.get("gamma", 0.99) <= 1:
        raise ValueError("training.gamma must be in (0, 1]")
    if not 0 <= training.get("ent_coef", 0.0) < float("inf"):
        raise ValueError("training.ent_coef must be finite and nonnegative")
    count = config.get("environment", {}).get("vehicles_count", 20)
    if type(count) is not int or count < 0:
        raise ValueError("environment.vehicles_count must be a nonnegative integer")
    return config


def timestamp():
    return datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")


def selected_rewards(value):
    return REWARDS if value == "all" else (value,)
