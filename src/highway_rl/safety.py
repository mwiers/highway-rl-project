"""Bumper-clearance TTC and THW on the native straight highway, in SI units."""

from dataclasses import dataclass
from math import cos, isfinite, sin


@dataclass(frozen=True)
class SafetySample:
    ttc_s: float | None
    thw_s: float | None


def calculate_safety(clearance_m, ego_speed_mps, lead_speed_mps):
    """Use longitudinal speeds; None denotes a measurement that is inapplicable.

    Contact/overlap has zero TTC even without closing. THW requires positive
    ego speed; a positive-gap TTC requires positive relative closing speed.
    """
    if clearance_m is None:
        return SafetySample(None, None)
    if not all(isfinite(v) for v in (clearance_m, ego_speed_mps, lead_speed_mps)):
        raise ValueError("Safety calculations require finite physical state")
    gap = max(0.0, clearance_m)
    closing_speed = ego_speed_mps - lead_speed_mps
    ttc = 0.0 if gap == 0 else (gap / closing_speed if closing_speed > 0 else None)
    thw = gap / ego_speed_mps if ego_speed_mps > 0 else None
    return SafetySample(ttc, thw)


def projected_extents(vehicle):
    """Half length and width of an oriented vehicle projected onto road x/y."""
    c, s = abs(cos(vehicle.heading)), abs(sin(vehicle.heading))
    return ((c * vehicle.LENGTH + s * vehicle.WIDTH) / 2,
            (s * vehicle.LENGTH + c * vehicle.WIDTH) / 2)


def lane_bounds(native):
    """Read lane bands from the actual standard highway-v0 road."""
    lanes = native.road.network.all_side_lanes(native.vehicle.lane_index)
    bounds = []
    for index in lanes:
        lane = native.road.network.get_lane(index)
        if lane.heading != 0:
            raise ValueError("Safety geometry supports the native straight highway only")
        center_y = float(lane.position(0, 0)[1])
        bounds.append((center_y - lane.width / 2, center_y + lane.width / 2))
    return tuple(bounds)


def occupied_lanes(vehicle, bounds):
    """Count positive footprint overlap, including both lanes while straddling."""
    half_width = projected_extents(vehicle)[1]
    lower, upper = vehicle.position[1] - half_width, vehicle.position[1] + half_width
    return {i for i, (left, right) in enumerate(bounds)
            if max(lower, left) < min(upper, right)}


def measure_safety(ego, vehicles, bounds):
    """Nearest bumper-clearance leader per occupied lane, then minimum TTC/THW.

    Forward interactions have a leading center at or ahead of the ego center.
    Rear vehicles and intended target lanes that are not yet occupied do not
    enter these longitudinal following metrics. Each metric takes its own
    minimum across the applicable lane leaders.
    """
    ego_front = ego.position[0] + projected_extents(ego)[0]
    ego_lanes = occupied_lanes(ego, bounds)
    nearest = {}
    for other in vehicles:
        if other is ego or other.position[0] < ego.position[0]:
            continue
        shared = ego_lanes.intersection(occupied_lanes(other, bounds))
        if not shared:
            continue
        gap = float(other.position[0] - projected_extents(other)[0] - ego_front)
        for lane in shared:
            if lane not in nearest or gap < nearest[lane][0]:
                nearest[lane] = (gap, other)
    samples = [calculate_safety(gap, ego.speed * cos(ego.heading),
                                lead.speed * cos(lead.heading))
               for gap, lead in nearest.values()]
    return SafetySample(
        min((s.ttc_s for s in samples if s.ttc_s is not None), default=None),
        min((s.thw_s for s in samples if s.thw_s is not None), default=None),
    )
