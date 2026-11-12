"""Load the experiment settings and create the unchanged native M0 environment."""

from pathlib import Path
from typing import Any

import gymnasium as gym
import highway_env  # Registers highway-v0 with Gymnasium.
import yaml

from .config import require_authorized, validate_structure, validate_treatment


def load_experiment_config(path: str | Path) -> dict[str, Any]:
    """Read a YAML experiment file; pending settings remain Python None values."""
    with Path(path).open(encoding="utf-8") as stream:
        config = yaml.safe_load(stream)
    if not isinstance(config, dict):
        raise ValueError("The experiment config must be a YAML mapping.")
    return config


def create_environment(
    config_path: str | Path,
    *,
    render_mode: str | None = None,
) -> gym.Env:
    """Create highway-v0 without reward overrides; the caller owns reset/close.

    Pass an explicit config path so the same function works from any directory.
    Headless execution is the default. Seeding belongs to env.reset(seed=...).
    """
    config = load_experiment_config(config_path)
    require_authorized(config)
    if config["reward"]["active_model"] != "M0":
        raise NotImplementedError("Only the native M0 reward is implemented in Step 1.")
    environment = config["environment"]
    if environment["id"] != "highway-v0":
        raise ValueError("This experiment uses highway-v0.")
    return gym.make(
        environment["id"],
        config=environment["config"],
        render_mode=render_mode,
    )


def make_run_environment(config, treatment):
    """Create an authorized native environment; fail before its implicit reset.

    M0 is the exact native class, with no reward wrapper or equation copy.
    M1/M2 remain gated until the approved penalty functions are implemented.
    """
    require_authorized(config)
    validate_structure(config)
    validate_treatment(config, treatment)
    if treatment == "M0":
        return gym.make("highway-v0", config=config["environment"]["config"], render_mode=None)
    # Future approved term implementations plug into this narrow integration.
    # build_penalty also fails closed BEFORE gym.make while functions are pending.
    from .rewards import SafetyRewardWrapper, build_penalty
    ttc = build_penalty(config["reward"]["ttc"])
    thw = build_penalty(config["reward"]["thw"]) if treatment == "M2" else None
    native = gym.make("highway-v0", config=config["environment"]["config"], render_mode=None)
    return SafetyRewardWrapper(native, config, treatment, ttc, thw)
