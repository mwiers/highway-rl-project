"""Pure hand calculations and fake vehicles; no experimental thresholds."""

from math import pi

import pytest

from conftest import fake_vehicle
from highway_rl.config import ConfigError
from highway_rl.safety import calculate_safety, measure_physical_state, projected_half_length, time_headway, time_to_collision

TEST_GEOMETRY = {"approved": True, "convention": "occupied_lane_projected_rectangles_v1"}  # TEST ONLY


@pytest.mark.parametrize("lead_speed,expected", [(25, 6), (15, 2)])
def test_proposal_30_m_clear_gap(lead_speed, expected):
    assert time_to_collision(30, 30, lead_speed) == expected
    assert time_headway(30, 30) == 1


@pytest.mark.parametrize("gap", [None, 0, -1, float("nan"), float("inf")])
def test_invalid_clearance_is_missing_not_zero(gap):
    sample = calculate_safety(gap, 30, 20)
    assert sample.ttc_s is sample.thw_s is None
    assert sample.ttc_reason == "invalid_gap"


@pytest.mark.parametrize("ego_speed,lead_speed,ttc,thw", [(25, 25, None, 1.2), (20, 30, None, 1.5), (0, 0, None, None), (0, -5, 6, None)])
def test_nonclosing_and_stationary_cases(ego_speed, lead_speed, ttc, thw):
    sample = calculate_safety(30, ego_speed, lead_speed)
    assert sample.ttc_s == ttc
    assert sample.thw_s == thw


def test_no_leader_and_nonfinite_speed():
    assert calculate_safety(None, 30, 0, has_leader=False).ttc_reason == "no_leader"
    assert calculate_safety(30, float("nan"), 0).ttc_reason == "invalid_speed"


def test_adapter_refuses_unapproved_geometry():
    with pytest.raises(ConfigError, match="gated"):
        measure_physical_state(fake_vehicle(), [], {"approved": False})


def test_fake_leader_selection_excludes_adjacent_and_rear_vehicles():
    ego = fake_vehicle(speed=30)
    vehicles = [ego, fake_vehicle(x=10, lane=1, speed=0), fake_vehicle(x=-10),
                fake_vehicle(x=35, speed=25), fake_vehicle(x=60, speed=10)]
    sample = measure_physical_state(ego, vehicles, TEST_GEOMETRY)
    assert sample.clear_gap_m == 30  # 35 m center distance minus two 2.5 m extents.
    assert sample.ttc_s == 6
    assert sample.thw_s == 1


def test_proposed_lane_transition_rule_is_explicit():
    ego = fake_vehicle(speed=30, lane=0, target=1)
    vehicles = [ego, fake_vehicle(x=10, lane=1, speed=0), fake_vehicle(x=35, lane=0, speed=25)]
    sample = measure_physical_state(ego, vehicles, TEST_GEOMETRY)
    assert sample.lane_transition and sample.ttc_s == 6
    ego.lane_index = ("0", "1", 1)
    changed = measure_physical_state(ego, vehicles, TEST_GEOMETRY)
    assert not changed.lane_transition
    assert changed.clear_gap_m == 5


def test_rotated_rectangle_extents_and_overlap():
    assert projected_half_length(fake_vehicle(heading=pi / 2)) == pytest.approx(1)
    ego = fake_vehicle()
    assert measure_physical_state(ego, [ego, fake_vehicle(x=3)], TEST_GEOMETRY).ttc_reason == "invalid_gap"
    ego.on_road = False
    assert measure_physical_state(ego, [ego], TEST_GEOMETRY).ttc_reason == "off_road"
