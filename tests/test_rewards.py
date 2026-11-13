"""Selected penalty mathematics and retained synthetic composition; no simulation."""

from unittest.mock import Mock

import pytest

from conftest import SyntheticEnvironment
from highway_rl.config import ConfigError, validate_treatment
from highway_rl.rewards import SafetyRewardWrapper, build_penalty, compose_reward
from highway_rl.safety import SafetySample


def test_m0_passes_native_reward_without_safety_calls():
    callback = Mock(side_effect=AssertionError("M0 must not shape reward"))
    components = compose_reward(0.8, "M0", ttc_penalty=callback)
    assert components.total_reward == 0.8
    assert components.native_reward == 0.8
    callback.assert_not_called()


def test_synthetic_additive_composition_uses_same_ttc_term():
    sample = SafetySample(2, 1, "valid", "valid")
    # Constant outputs below are synthetic composition fixtures, not candidate curves.
    ttc, thw = Mock(return_value=-0.2), Mock(return_value=-0.1)
    m1 = compose_reward(0.8, "M1", sample, ttc_penalty=ttc, missing_handling="neutral")
    m2 = compose_reward(0.8, "M2", sample, ttc_penalty=ttc, thw_penalty=thw, missing_handling="neutral")
    assert m1.total_reward == pytest.approx(0.6)
    assert m2.total_reward == pytest.approx(m1.total_reward - 0.1)
    assert m1.ttc_contribution == m2.ttc_contribution
    assert m1.native_reward == m2.native_reward == 0.8
    assert ttc.call_count == 2


def test_missing_measurements_need_explicit_neutral_rule():
    sample = SafetySample(None, None, "no_leader", "no_leader")
    callback = Mock(side_effect=AssertionError("Undefined values must not enter shaping"))
    assert compose_reward(0.8, "M2", sample, ttc_penalty=callback, thw_penalty=callback, missing_handling="neutral").total_reward == 0.8
    with pytest.raises(ConfigError, match="explicitly approved"):
        compose_reward(0.8, "M1", sample, ttc_penalty=callback)


@pytest.mark.parametrize("contribution", [float("nan"), float("inf"), 0.2])
def test_bad_penalties_are_refused(contribution):
    with pytest.raises(ValueError, match="finite and nonpositive"):
        compose_reward(0.8, "M1", SafetySample(1, 1, "valid", "valid"), ttc_penalty=lambda value: contribution, missing_handling="neutral")


@pytest.mark.parametrize("treatment", ["M1", "M2"])
def test_pending_reward_settings_fail_closed(pending_config, treatment):
    with pytest.raises(ConfigError, match="approval"):
        validate_treatment(pending_config, treatment)
    with pytest.raises(ConfigError, match="threshold_s"):
        build_penalty(pending_config["reward"]["ttc"])
    # Unknown TEST ONLY shape names cannot select an unapproved alternate curve.
    with pytest.raises(ConfigError, match="bounded_linear"):
        build_penalty({"threshold_s": 3, "penalty_weight": 0.1, "shape": "SYNTHETIC", "reference": "TEST ONLY"})


def test_wrapper_calls_native_step_once_and_preserves_signature(synthetic_config):
    native = SyntheticEnvironment()
    native.step = Mock(wraps=native.step)
    synthetic_config["reward"]["missing_value_handling"] = "neutral"  # TEST ONLY
    wrapped = SafetyRewardWrapper(native, synthetic_config, "M2", lambda value: -0.2, lambda value: -0.1)
    wrapped.reset(seed=11)
    observation, reward, terminated, truncated, info = wrapped.step(1)
    assert observation.shape == (5, 5)
    assert reward == pytest.approx(0.5)
    assert not terminated and not truncated
    assert info["reward_components"]["native_reward"] == 0.8
    native.step.assert_called_once_with(1)
    wrapped.close()


@pytest.mark.parametrize("measure,metric,expected", [
    ("ttc", 0, 0.25), ("ttc", 1, 0.125), ("ttc", 2, 0), ("ttc", 3, 0),
    ("thw", 0, 0.10), ("thw", 1.5, 0.05), ("thw", 3, 0), ("thw", 4, 0),
    ("ttc", None, 0), ("thw", None, 0),
])
def test_real_selected_penalty_values(selected_config, measure, metric, expected):
    assert build_penalty(selected_config["reward"][measure])(metric) == pytest.approx(-expected)


def test_selected_reward_clipping_is_separate_from_term_composition(selected_config):
    ttc = build_penalty(selected_config["reward"]["ttc"])
    thw = build_penalty(selected_config["reward"]["thw"])
    sample = SafetySample(0, 0, "overlap", "overlap")
    m1 = compose_reward(0.2, "M1", sample, ttc_penalty=ttc, missing_handling="neutral")
    m2 = compose_reward(0.2, "M2", sample, ttc_penalty=ttc, thw_penalty=thw, missing_handling="neutral")
    assert m1.unclipped_reward == pytest.approx(-0.05)
    assert m2.unclipped_reward == pytest.approx(m1.unclipped_reward - 0.10)
    assert m1.final_reward == m2.final_reward == 0
    assert compose_reward(-0.2, "M0").final_reward == -0.2  # M0 never inherits the new floor.


def test_native_reward_hook_calls_baseline_once_without_advancing_environment(selected_config, monkeypatch):
    from highway_rl import rewards
    sample = SafetySample(1, 1.5, "valid", "valid")
    sampler = Mock(return_value=sample)
    monkeypatch.setattr(rewards, "sample_environment", sampler)
    class FakeNative:
        def _reward(self, action):
            self.native_calls += 1
            return 0.8
        def _info(self, obs, action=None):
            return {"action": action}
    class FakeShaped(rewards.SafetyRewardHook, FakeNative):
        def __init__(self):
            self.native_calls = 0
            self.experiment = selected_config
            self.treatment = "M2"
            self.ttc_penalty = build_penalty(selected_config["reward"]["ttc"])
            self.thw_penalty = build_penalty(selected_config["reward"]["thw"])
    fake = FakeShaped()
    assert fake._reward(1) == pytest.approx(0.625)
    info = fake._info(None, 1)
    assert fake.native_calls == sampler.call_count == 1
    assert info["reward_components"]["ttc_penalty"] == 0.125
    assert info["safety"]["ttc_reason"] == "valid"
