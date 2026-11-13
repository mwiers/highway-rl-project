"""Pure hand calculations and fake vehicles; no experimental thresholds."""

from math import pi

import pytest

from conftest import fake_vehicle
from highway_rl.config import ConfigError
from highway_rl.safety import calculate_safety, measure_physical_state, projected_half_length, time_headway, time_to_collision

TEST_GEOMETRY = {"approved": True, "convention": "occupied_lane_projected_rectangles_v1", "overlap_ttc_policy": "zero_margin"}


@pytest.mark.parametrize("lead_speed,expected", [(25, 6), (15, 2)])
def test_proposal_30_m_clear_gap(lead_speed, expected):
    assert time_to_collision(30, 30, lead_speed) == expected
    assert time_headway(30, 30) == 1


@pytest.mark.parametrize("gap", [None, float("nan"), float("inf")])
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
    with pytest.raises(ConfigError, match="requires"):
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
    assert not sample.lane_transition and sample.ttc_s == 6  # Target alone does not change occupied footprint.
    ego.position[1] = 2.0  # Footprint now physically straddles lanes 0 and 1.
    changed = measure_physical_state(ego, vehicles, TEST_GEOMETRY)
    assert changed.lane_transition
    assert changed.clear_gap_m == 5


def test_rotated_rectangle_extents_and_overlap():
    assert projected_half_length(fake_vehicle(heading=pi / 2)) == pytest.approx(1)
    ego = fake_vehicle()
    assert measure_physical_state(ego, [ego, fake_vehicle(x=3)], TEST_GEOMETRY).ttc_reason == "overlap"
    ego.position[1] = -100
    assert measure_physical_state(ego, [ego], TEST_GEOMETRY).ttc_reason == "invalid_geometry"


@pytest.mark.parametrize("gap", [0, -1, -20])
@pytest.mark.parametrize("ego_speed,lead_speed", [(25, 25), (20, 30), (0, 0), (-1, 0)])
def test_overlap_precedence_and_stationary_thw(gap, ego_speed, lead_speed):
    sample = calculate_safety(gap, ego_speed, lead_speed)
    assert sample.ttc_s == 0 and sample.ttc_reason == "overlap"
    assert sample.ttc_exposure
    assert sample.clear_gap_m == 0
    assert sample.thw_s == (0 if ego_speed > 0 else None)
    assert sample.thw_exposure == (ego_speed > 0)


def test_nonclosing_has_exposure_but_no_numeric_ttc():
    sample = calculate_safety(30, 25, 25)
    assert sample.ttc_s is None and sample.ttc_reason == "not_closing"
    assert sample.ttc_exposure and sample.thw_exposure
    missing = calculate_safety(None, 25, 25, has_leader=False)
    assert not missing.ttc_exposure and not missing.thw_exposure


def test_footprint_straddling_uses_independent_worst_margins():
    ego = fake_vehicle(speed=30)
    ego.position[1] = 2
    vehicles = [ego, fake_vehicle(x=35, lane=0, speed=10), fake_vehicle(x=15, lane=1, speed=29)]
    sample = measure_physical_state(ego, vehicles, TEST_GEOMETRY)
    assert sample.occupied_lanes == (0, 1)
    assert sample.ttc_s == 1.5  # Lane 0: 30 m / 20 m/s.
    assert sample.thw_s == pytest.approx(10 / 30)  # Lane 1 supplies the smaller headway.


def test_nearest_is_selected_by_clear_bumper_gap_not_center():
    ego = fake_vehicle(speed=30)
    short = fake_vehicle(x=30, speed=20)
    long = fake_vehicle(x=35, speed=20)
    long.LENGTH = 30
    sample = measure_physical_state(ego, [ego, short, long], TEST_GEOMETRY)
    assert sample.clear_gap_m == 17.5
    assert sample.ttc_s == 1.75


def test_physical_footprint_overrides_lane_labels_and_boundary_contact():
    from highway_rl.safety import default_lane_bounds, footprint_lanes
    ego = fake_vehicle()
    lead = fake_vehicle(x=35)
    lead.lane_index = ("0", "1", 3)  # Deliberately inaccurate metadata: physical position stays lane 0.
    assert measure_physical_state(ego, [ego, lead], TEST_GEOMETRY).thw_s == 1.2
    ego.position[1] = 1  # Upper edge touches y=2; no positive-area occupancy in lane 1.
    assert footprint_lanes(ego, default_lane_bounds()) == (0,)
    ego.heading = pi / 4
    assert footprint_lanes(ego, default_lane_bounds()) == (0, 1)
