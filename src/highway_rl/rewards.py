"""Additive safety-reward interface; no scientific penalty curve is selected."""

from dataclasses import dataclass, asdict
from math import isfinite

import gymnasium as gym

from .config import ConfigError, positive
from .safety import sample_environment


@dataclass(frozen=True)
class RewardComponents:
    native_reward: float
    ttc_contribution: float
    thw_contribution: float
    total_reward: float


def compose_reward(native_reward, treatment, sample=None, *, ttc_penalty=None, thw_penalty=None, missing_handling=None):
    """Compose explicit contributions. Injected callables are used by pure tests.

    Actual CLI construction uses build_penalty(), which intentionally refuses
    unknown/unapproved scientific functions. Nothing here chooses a curve.
    """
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
    return RewardComponents(native_reward, ttc, thw, total)


def build_penalty(settings):
    """Stable parameter interface; implement the approved formula in a later task."""
    positive(settings.get("threshold_s"), "reward threshold_s")
    positive(settings.get("penalty_weight"), "reward penalty_weight")
    if not settings.get("shape") or not settings.get("reference"):
        raise ConfigError("Penalty shape and literature reference are approval-required.")
    raise NotImplementedError("No TTC/THW shaping function has been scientifically approved or implemented.")


class SafetyRewardWrapper(gym.Wrapper):
    """Native step executes exactly once; add terms on the same post-step state.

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
