"""SI-unit safety arithmetic and an explicitly gated physical-state proposal.

The proposed adapter uses occupied-lane IDs and axis-projected rectangles on
the native straight x-axis highway. It is NOT an approved scientific choice.
"""

from dataclasses import dataclass
from math import cos, sin, isfinite

from .config import ConfigError


@dataclass(frozen=True)
class SafetySample:
    ttc_s: float | None
    thw_s: float | None
    ttc_reason: str
    thw_reason: str
    clear_gap_m: float | None = None
    lane_transition: bool = False


def calculate_safety(clear_gap_m, ego_vx_mps, lead_vx_mps, *, has_leader=True):
    """Calculate from bumper clearance, never from policy observation features.

    A nonpositive/invalid gap is undefined geometry, not zero TTC or zero risk.
    A stopped ego can still have a valid TTC if the lead moves toward it.
    """
    if not has_leader:
        return SafetySample(None, None, "no_leader", "no_leader")
    if clear_gap_m is None or not isfinite(clear_gap_m) or clear_gap_m <= 0:
        return SafetySample(None, None, "invalid_gap", "invalid_gap")
    if not isfinite(ego_vx_mps) or not isfinite(lead_vx_mps):
        return SafetySample(None, None, "invalid_speed", "invalid_speed", clear_gap_m)
    closing = ego_vx_mps - lead_vx_mps
    ttc = clear_gap_m / closing if closing > 0 else None
    thw = clear_gap_m / ego_vx_mps if ego_vx_mps > 0 else None
    # Extreme finite inputs can overflow a quotient; preserve missingness.
    return SafetySample(
        ttc if ttc is not None and isfinite(ttc) else None,
        thw if thw is not None and isfinite(thw) else None,
        "valid" if ttc is not None and isfinite(ttc) else ("non_closing" if closing <= 0 else "invalid_arithmetic"),
        "valid" if thw is not None and isfinite(thw) else ("nonpositive_ego_speed" if ego_vx_mps <= 0 else "invalid_arithmetic"),
        clear_gap_m,
    )


def time_to_collision(clear_gap_m, ego_vx_mps, lead_vx_mps):
    """Return seconds for positive clearance and closing speed, otherwise None."""
    return calculate_safety(clear_gap_m, ego_vx_mps, lead_vx_mps).ttc_s


def time_headway(clear_gap_m, ego_vx_mps):
    """Return seconds for positive clearance and ego forward speed, otherwise None."""
    return calculate_safety(clear_gap_m, ego_vx_mps, 0).thw_s


def projected_half_length(vehicle):
    """Project the installed oriented L x W vehicle rectangle onto global x."""
    values = (vehicle.LENGTH, vehicle.WIDTH, vehicle.heading)
    if not all(isfinite(v) for v in values) or vehicle.LENGTH <= 0 or vehicle.WIDTH <= 0:
        raise ValueError("Invalid vehicle rectangle geometry.")
    return (abs(cos(vehicle.heading)) * vehicle.LENGTH + abs(sin(vehicle.heading)) * vehicle.WIDTH) / 2


def measure_physical_state(ego, vehicles, geometry):
    """Apply the proposed convention ONLY after explicit approval.

    Nearest nonnegative center-x separation in ego.lane_index, excluding ego.
    Use occupied lane, never target lane. At transitions, retain this rule and
    flag target != occupied; actual occupied-index changes count as lane changes.
    Nonpositive projected clearances and off-road states stay undefined.
    """
    if geometry.get("approved") is not True or geometry.get("convention") != "occupied_lane_projected_rectangles_v1":
        raise ConfigError("Physical safety adapter is gated pending gap/lane-convention approval.")
    transition = tuple(ego.lane_index) != tuple(ego.target_lane_index)
    if not ego.on_road:
        return SafetySample(None, None, "off_road", "off_road", lane_transition=transition)
    if not all(isfinite(float(x)) for x in ego.position):
        return SafetySample(None, None, "invalid_geometry", "invalid_geometry", lane_transition=transition)
    eligible = [v for v in vehicles if v is not ego
                and tuple(v.lane_index) == tuple(ego.lane_index)
                and isfinite(float(v.position[0])) and v.position[0] >= ego.position[0]]
    if not eligible:
        sample = calculate_safety(None, 0, 0, has_leader=False)
    else:
        lead = min(eligible, key=lambda v: v.position[0] - ego.position[0])
        try:
            gap = float(lead.position[0] - ego.position[0]) - projected_half_length(ego) - projected_half_length(lead)
            sample = calculate_safety(gap, ego.speed * cos(ego.heading), lead.speed * cos(lead.heading))
        except ValueError:
            sample = SafetySample(None, None, "invalid_geometry", "invalid_geometry")
    return SafetySample(sample.ttc_s, sample.thw_s, sample.ttc_reason, sample.thw_reason, sample.clear_gap_m, transition)


def sample_environment(env, config):
    """Read true post-transition state without stepping or changing observations."""
    native = env.unwrapped
    return measure_physical_state(native.vehicle, native.road.vehicles, config["reward"]["geometry"])
