"""The native reward plus bounded, configurable longitudinal risk penalties."""

import gymnasium as gym

from .config import REWARDS
from .safety import lane_bounds, measure_safety


def linear_penalty(measurement, threshold):
    if measurement is None:
        return 0.0
    return max(0.0, min(1.0, 1.0 - measurement / threshold))


def shaped_reward(baseline, sample, reward, parameters):
    if reward not in REWARDS:
        raise ValueError(f"Unknown reward configuration: {reward}")
    if reward == "M0":
        return baseline
    penalty = parameters["ttc_weight"] * linear_penalty(
        sample.ttc_s, parameters["ttc_threshold_s"])
    if reward == "M2":
        penalty += parameters["thw_weight"] * linear_penalty(
            sample.thw_s, parameters["thw_threshold_s"])
    return max(0.0, baseline - penalty)


class SafetyReward(gym.Wrapper):
    """Measure post-action state once for both rewards and evaluation."""

    def __init__(self, env, reward, parameters):
        super().__init__(env)
        if reward not in REWARDS:
            raise ValueError(f"Unknown reward configuration: {reward}")
        self.reward_configuration = reward
        self.parameters = parameters

    def reset(self, **kwargs):
        observation, info = self.env.reset(**kwargs)
        self.bounds = lane_bounds(self.unwrapped)
        return observation, info

    def step(self, action):
        observation, baseline, terminated, truncated, info = self.env.step(action)
        native = self.unwrapped
        sample = measure_safety(native.vehicle, native.road.vehicles, self.bounds)
        reward = shaped_reward(baseline, sample, self.reward_configuration, self.parameters)
        info = dict(info, baseline_reward=float(baseline),
                    ttc_s=sample.ttc_s, thw_s=sample.thw_s)
        return observation, reward, terminated, truncated, info
