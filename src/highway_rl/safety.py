"""Physical footprint safety measures in SI units, shared by reward and metrics."""

from dataclasses import dataclass, replace
from math import cos, sin, isfinite

from .config import ConfigError

SAFETY_STATUSES = ("valid", "overlap", "no_leader", "not_closing", "stationary",
                   "invalid_geometry", "invalid_gap", "invalid_speed", "invalid_arithmetic")


@dataclass(frozen=True)
class SafetySample:
    ttc_s: float | None
    thw_s: float | None
    ttc_reason: str
    thw_reason: str
    clear_gap_m: float | None = None
    lane_transition: bool = False
    ttc_exposure: bool = False
    thw_exposure: bool = False
    occupied_lanes: tuple[int, ...] = ()


def calculate_safety(clear_gap_m: float | None, ego_vx_mps: float, lead_vx_mps: float,
                     *, has_leader: bool = True) -> SafetySample:
    """Return finite times or None, with separate exposure-opportunity flags.

    Prompter clarification: valid overlap/contact is TTC=0 even without closing;
    stationary THW remains unavailable. Negative clearances clamp to zero.
    Positive-gap non-closing states have no finite TTC but DO enter exposure.
    """
    if not has_leader:
        return SafetySample(None, None, "no_leader", "no_leader")
    if clear_gap_m is None or not isfinite(clear_gap_m):
        return SafetySample(None, None, "invalid_gap", "invalid_gap")
    if not isfinite(ego_vx_mps) or not isfinite(lead_vx_mps):
        return SafetySample(None, None, "invalid_speed", "invalid_speed")
    gap = max(0.0, clear_gap_m)
    if gap == 0:
        return SafetySample(0.0, 0.0 if ego_vx_mps > 0 else None, "overlap",
                            "overlap" if ego_vx_mps > 0 else "stationary", gap,
                            ttc_exposure=True, thw_exposure=ego_vx_mps > 0)
    closing = ego_vx_mps - lead_vx_mps
    ttc = gap / closing if closing > 0 else None
    thw = gap / ego_vx_mps if ego_vx_mps > 0 else None
    ttc_reason = "not_closing" if closing <= 0 else "valid"
    thw_reason = "stationary" if ego_vx_mps <= 0 else "valid"
    if ttc is not None and not isfinite(ttc):
        ttc, ttc_reason = None, "invalid_arithmetic"
    if thw is not None and not isfinite(thw):
        thw, thw_reason = None, "invalid_arithmetic"
    return SafetySample(ttc, thw, ttc_reason, thw_reason, gap,
                        ttc_exposure=ttc_reason != "invalid_arithmetic",
                        thw_exposure=ego_vx_mps > 0 and thw_reason != "invalid_arithmetic")


def time_to_collision(clear_gap_m: float, ego_vx_mps: float, lead_vx_mps: float) -> float | None:
    """Return closing TTC in seconds; overlap is zero, non-closing is None."""
    return calculate_safety(clear_gap_m, ego_vx_mps, lead_vx_mps).ttc_s


def time_headway(clear_gap_m: float, ego_vx_mps: float) -> float | None:
    """Return longitudinal gap time in seconds, or None for nonpositive ego speed."""
    return calculate_safety(clear_gap_m, ego_vx_mps, 0).thw_s


def projected_extents(vehicle) -> tuple[float, float]:
    """Project the installed oriented LENGTH x WIDTH rectangle onto global x/y."""
    values = (*vehicle.position, vehicle.LENGTH, vehicle.WIDTH, vehicle.heading, vehicle.speed)
    if not all(isfinite(float(v)) for v in values) or vehicle.LENGTH <= 0 or vehicle.WIDTH <= 0:
        raise ValueError("Invalid vehicle rectangle/state geometry.")
    c, s = abs(cos(vehicle.heading)), abs(sin(vehicle.heading))
    return ((c * vehicle.LENGTH + s * vehicle.WIDTH) / 2,
            (s * vehicle.LENGTH + c * vehicle.WIDTH) / 2)


def projected_half_length(vehicle) -> float:
    """Preserve the original pure helper for longitudinal rectangle projection."""
    return projected_extents(vehicle)[0]


def default_lane_bounds() -> tuple[tuple[float, float], ...]:
    """Native straight-road bands for pure fixtures; runtime reads the actual road."""
    from highway_env.envs.highway_env import HighwayEnv
    from highway_env.road.lane import AbstractLane
    width = AbstractLane.DEFAULT_WIDTH
    return tuple(((i - 0.5) * width, (i + 0.5) * width)
                 for i in range(HighwayEnv.default_config()["lanes_count"]))


def footprint_lanes(vehicle, lane_bounds) -> tuple[int, ...]:
    """Lanes with positive lateral footprint area; boundary-only tangency is not straddling."""
    _, half_width = projected_extents(vehicle)
    lower, upper = vehicle.position[1] - half_width, vehicle.position[1] + half_width
    return tuple(i for i, (left, right) in enumerate(lane_bounds)
                 if max(lower, left) < min(upper, right))


def measure_physical_state(ego, vehicles, geometry, *, lane_bounds=None) -> SafetySample:
    """Find nearest clear-gap leader per footprint-shared lane, then worst margins.

    On the native straight x-axis road, leading centers are at/after ego center
    (the retained Step 2 eligibility rule). Rank those vehicles by rear-bumper
    clearance, not center distance. Compute minima for TTC/THW independently.
    The policy's target lane and truncated observation never select leaders.
    """
    if (geometry.get("approved") is not True
            or geometry.get("convention") != "occupied_lane_projected_rectangles_v1"
            or geometry.get("overlap_ttc_policy") != "zero_margin"):
        raise ConfigError("Physical safety adapter requires the selected footprint/zero-margin geometry convention.")
    bounds = default_lane_bounds() if lane_bounds is None else lane_bounds
    invalid = SafetySample(None, None, "invalid_geometry", "invalid_geometry")
    try:
        ego_half, _ = projected_extents(ego)
        occupied = footprint_lanes(ego, bounds)
        if not occupied:
            return invalid
        nearest = {}
        for vehicle in vehicles:
            if vehicle is ego:
                continue
            half_length, _ = projected_extents(vehicle)
            if vehicle.position[0] < ego.position[0]:
                continue
            shared = set(occupied).intersection(footprint_lanes(vehicle, bounds))
            gap = float(vehicle.position[0] - half_length - (ego.position[0] + ego_half))
            if not isfinite(gap):
                return invalid
            for lane in shared:
                if lane not in nearest or gap < nearest[lane][0]:
                    nearest[lane] = (gap, vehicle)
    except (ValueError, TypeError, AttributeError):
        return invalid
    if not nearest:
        return replace(calculate_safety(None, 0, 0, has_leader=False),
                       occupied_lanes=occupied, lane_transition=len(occupied) > 1)
    samples = [calculate_safety(gap, ego.speed * cos(ego.heading), lead.speed * cos(lead.heading))
               for gap, lead in nearest.values()]
    ttc_samples = [sample for sample in samples if sample.ttc_s is not None]
    thw_samples = [sample for sample in samples if sample.thw_s is not None]
    ttc_sample = (min(ttc_samples, key=lambda sample: sample.ttc_s) if ttc_samples
                  else next((sample for sample in samples if sample.ttc_exposure), samples[0]))
    thw_sample = (min(thw_samples, key=lambda sample: sample.thw_s) if thw_samples
                  else next((sample for sample in samples if sample.thw_exposure), samples[0]))
    return SafetySample(ttc_sample.ttc_s, thw_sample.thw_s, ttc_sample.ttc_reason, thw_sample.thw_reason,
                        min(sample.clear_gap_m for sample in samples), len(occupied) > 1,
                        any(sample.ttc_exposure for sample in samples),
                        any(sample.thw_exposure for sample in samples), occupied)


def road_lane_bounds(native) -> tuple[tuple[float, float], ...]:
    """Read actual native StraightLane bounds; reject unsupported coordinate frames."""
    lanes = native.road.network.graph["0"]["1"]
    bounds = []
    for lane in lanes:
        if lane.heading != 0 or not isfinite(lane.width) or lane.width <= 0:
            raise ValueError("Metric adapter requires the native straight x-axis lane frame.")
        center_y = float(lane.position(0, 0)[1])
        bounds.append((center_y - lane.width / 2, center_y + lane.width / 2))
    return tuple(bounds)


def sample_environment(env, config) -> SafetySample:
    """Read post-transition physical state without stepping or altering policy input."""
    native = env.unwrapped
    return measure_physical_state(native.vehicle, native.road.vehicles, config["reward"]["geometry"],
                                  lane_bounds=road_lane_bounds(native))
