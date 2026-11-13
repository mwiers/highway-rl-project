"""Fake post-step aggregation, never a real environment rollout."""

import pytest

from conftest import SyntheticEnvironment, synthetic_steps
from highway_rl.metrics import collect_state, summarize_episode


def summary(steps):
    return summarize_episode(steps, initial_lane="0", start_time_s=0, ttc_threshold_s=3.0, thw_threshold_s=2.0)  # TEST ONLY thresholds


def test_applicable_denominators_speed_and_realized_lane_changes():
    result = summary(synthetic_steps())
    assert result["total_samples"] == 2
    assert result["ttc_valid_samples"] == 1
    assert result["low_ttc_fraction"] == 0.5  # Positive-gap non-closing sample remains in exposure.
    assert result["ttc_exposure_samples"] == 2
    assert result["thw_valid_samples"] == 2
    assert result["low_thw_fraction"] == 0.5
    assert result["mean_speed_mps"] == 15
    assert result["episode_duration_s"] == 2
    assert result["lane_changes"] == 1  # Two commands, one realized lane transition.
    assert not result["collision"]
    assert result["completion_reason"] == "time_limit"


def test_no_applicable_samples_remain_null():
    result = summary(synthetic_steps(ttc=None, thw=None))
    assert result["low_ttc_fraction"] is result["low_thw_fraction"] is None
    assert result["min_ttc_s"] is result["min_thw_s"] is None
    assert result["ttc_valid_samples"] == result["thw_valid_samples"] == 0


def test_termination_is_not_automatically_a_collision():
    steps = synthetic_steps()
    steps[-1].update(terminated=True, truncated=False)
    result = summary(steps)
    assert result["completion_reason"] == "terminated"
    assert not result["collision"]
    steps[-1]["truncated"] = True
    assert summary(steps)["completion_reason"] == "terminated_and_truncated"
    assert summary(synthetic_steps(collision=True))["completion_reason"] == "collision"


def test_final_transition_exactly_once_and_complete():
    with pytest.raises(ValueError, match="at least one"):
        summary([])
    steps = synthetic_steps()
    with pytest.raises(ValueError, match="exactly once"):
        summary(steps + [steps[-1]])
    steps[-1]["truncated"] = False
    with pytest.raises(ValueError, match="incomplete"):
        summary(steps)


def test_threshold_comparison_is_strictly_below():
    steps = synthetic_steps(ttc=3, thw=2)
    result = summary(steps)
    assert result["low_ttc_fraction"] == 0
    assert result["low_thw_fraction"] == 0


def test_state_collector_reads_fake_physical_state_and_not_info(synthetic_config):
    env = SyntheticEnvironment()
    env.vehicle.crashed = True
    state = collect_state(env, synthetic_config)
    assert state["collision"] is True
    assert state["ttc_s"] == 6
    assert state["thw_s"] == 1.2
    assert state["ego_speed_mps"] == 25


def test_all_nonclosing_ttc_has_zero_exposure_fraction_and_missing_minimum():
    result = summary(synthetic_steps(ttc=None))
    assert result["ttc_valid_samples"] == 0
    assert result["ttc_exposure_samples"] == result["ttc_status_not_closing_samples"] == 2
    assert result["low_ttc_fraction"] == 0
    assert result["min_ttc_s"] is None


def test_overlap_zero_is_a_valid_low_margin_sample():
    steps = synthetic_steps(ttc=0, thw=0)
    steps[0].update(ttc_reason="overlap", thw_reason="overlap")
    result = summary(steps)
    assert result["min_ttc_s"] == result["min_thw_s"] == 0
    assert result["ttc_status_overlap_samples"] == 1
    assert result["low_ttc_samples"] == 1 and result["ttc_exposure_samples"] == 2
