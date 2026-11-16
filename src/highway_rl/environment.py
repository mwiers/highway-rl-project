"""Create a common HighwayEnv task for each reward comparison."""

import gymnasium as gym
import highway_env  # noqa: F401 -- registers highway-v0 with Gymnasium

from .rewards import SafetyReward


def make_env(config, reward="M0"):
    settings = config.get("environment", {})
    env_id = settings.get("id", "highway-v0")
    if env_id not in ("highway-v0", "highway-fast-v0"):
        raise ValueError("Choose highway-v0 or highway-fast-v0")
    # An empty-road sanity check can override vehicle count. Normal traffic
    # experiments keep the selected task's traffic and timing defaults.
    overrides = {}
    if "high_speed_reward" in settings:
        overrides["high_speed_reward"] = settings["high_speed_reward"]
    if "vehicles_count" in settings:
        overrides["vehicles_count"] = settings["vehicles_count"]
    return SafetyReward(gym.make(env_id, render_mode=None, config=overrides),
                        reward, config["rewards"])
