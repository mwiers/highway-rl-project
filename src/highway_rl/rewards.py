"""Selected bounded-linear safety penalties, applied after the exact native reward."""

from dataclasses import dataclass, asdict
from math import isfinite

import gymnasium as gym

from .config import ConfigError, positive, require_authorized, validate_completeness
from .safety import sample_environment


@dataclass(frozen=True)
class RewardComponents:
    native_reward: float
    ttc_penalty: float
    thw_penalty: float
    final_reward: float
    unclipped_reward: float

    @property
    def ttc_contribution(self):
        return -self.ttc_penalty

    @property
    def thw_contribution(self):
        return -self.thw_penalty

    @property
    def total_reward(self):
        return self.final_reward


def compose_reward(native_reward, treatment, sample=None, *, ttc_penalty=None, thw_penalty=None, missing_handling=None):
    """Compose finite nonpositive contributions; floor only M1/M2 at zero."""
    if treatment not in ("M0", "M1", "M2"):
        raise ConfigError("Unknown reward treatment.")
    if not isfinite(native_reward):
        raise ValueError("Native reward must be finite.")
    ttc = thw = 0.0
    if treatment != "M0":
        if sample is None or ttc_penalty is None or missing_handling != "neutral":
            raise ConfigError("Safety terms and an explicitly approved missing-value handling rule are required.")
        ttc = 0.0 if sample.ttc_s is None else float(ttc_penalty(sample.ttc_s))
        if treatment == "M2":
            if thw_penalty is None:
                raise ConfigError("M2 requires the THW penalty in addition to the same TTC term.")
            thw = 0.0 if sample.thw_s is None else float(thw_penalty(sample.thw_s))
    if not all(isfinite(v) and v <= 0 for v in (ttc, thw)):
        raise ValueError("Safety penalty contributions must be finite and nonpositive.")
    total = native_reward + ttc + thw
    if not isfinite(total):
        raise ValueError("Total reward must be finite.")
    return RewardComponents(native_reward, -ttc, -thw, total if treatment == "M0" else max(0.0, total), total)


def bounded_linear_penalty(metric_s: float | None, threshold_s: float, weight: float) -> float:
    """Return a nonnegative bounded penalty; unavailable measurements are neutral."""
    positive(threshold_s, "reward threshold_s")
    positive(weight, "reward penalty_weight", zero=True)
    if weight > 1:
        raise ConfigError("Penalty weight must be <= 1.")
    if metric_s is None:
        return 0.0
    if not isfinite(metric_s) or metric_s < 0:
        raise ValueError("Safety metric must be finite and >= 0; overlap must be represented as zero.")
    return weight * min(1.0, max(0.0, 1.0 - metric_s / threshold_s))


def build_penalty(settings):
    """Bind the selected bounded-linear term; preserve the negative-contribution API."""
    positive(settings.get("threshold_s"), "reward threshold_s")
    positive(settings.get("penalty_weight"), "reward penalty_weight")
    if not settings.get("shape") or not settings.get("reference"):
        raise ConfigError("Penalty shape and literature reference are approval-required.")
    if settings["shape"] != "bounded_linear":
        raise ConfigError("Only the selected bounded_linear penalty is implemented.")
    if settings["penalty_weight"] > 1:
        raise ConfigError("Penalty weight must be <= 1.")
    return lambda metric: -bounded_linear_penalty(metric, settings["threshold_s"], settings["penalty_weight"])


class SafetyRewardHook:
    """Single native reward-hook override, also testable with a fake native base."""

    def reset(self, **kwargs):
        self.last_reward_components = None
        self.last_safety_sample = None
        return super().reset(**kwargs)

    def _reward(self, action):
        native_reward = super()._reward(action)  # Exactly once; never copy its equation.
        sample = sample_environment(self, self.experiment)
        components = compose_reward(native_reward, self.treatment, sample,
                                    ttc_penalty=self.ttc_penalty, thw_penalty=self.thw_penalty,
                                    missing_handling=self.experiment["reward"]["missing_value_handling"])
        self.last_reward_components, self.last_safety_sample = components, sample
        return components.final_reward

    def _info(self, obs, action=None):
        info = super()._info(obs, action)
        if self.last_reward_components is not None:
            info["reward_components"] = asdict(self.last_reward_components)
            info["safety"] = asdict(self.last_safety_sample)
        return info


from highway_env.envs.highway_env import HighwayEnv


class SafetyHighwayEnv(SafetyRewardHook, HighwayEnv):
    """Native highway dynamics with only the selected M1/M2 reward hook changed."""

    def __init__(self, experiment, treatment):
        require_authorized(experiment)
        validate_completeness(experiment, treatment)
        if treatment not in ("M1", "M2"):
            raise ConfigError("M0 must use the native HighwayEnv class.")
        self.experiment = experiment
        self.treatment = treatment
        self.ttc_penalty = build_penalty(experiment["reward"]["ttc"])
        self.thw_penalty = build_penalty(experiment["reward"]["thw"]) if treatment == "M2" else None
        super().__init__(config=experiment["environment"]["config"], render_mode=None)


class SafetyRewardWrapper(gym.Wrapper):
    """Retained Step 2 composition fixture interface; production uses the hook above.

    M0 is never wrapped by the factory. The Gymnasium signature and policy
    observation remain unchanged. Native info is retained with extra diagnostics.
    """

    def __init__(self, env, config, treatment, ttc_penalty, thw_penalty=None):
        super().__init__(env)
        self.experiment = config
        self.treatment = treatment
        self.ttc_penalty = ttc_penalty
        self.thw_penalty = thw_penalty

    def step(self, action):
        observation, native_reward, terminated, truncated, info = self.env.step(action)
        sample = sample_environment(self.env, self.experiment)
        components = compose_reward(
            native_reward, self.treatment, sample,
            ttc_penalty=self.ttc_penalty, thw_penalty=self.thw_penalty,
            missing_handling=self.experiment["reward"]["missing_value_handling"],
        )
        info = dict(info)
        info["reward_components"] = asdict(components)
        return observation, components.total_reward, terminated, truncated, info
