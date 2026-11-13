"""Common post-policy-step sampling; independent of training reward."""

from math import cos, isclose, isfinite

from .safety import SAFETY_STATUSES, sample_environment


def collect_state(env, config):
    """Read one physical post-transition sample, without stepping the simulator."""
    native = env.unwrapped
    ego = native.vehicle
    sample = sample_environment(env, config)
    speed = float(ego.speed * cos(ego.heading))
    if not isfinite(speed):
        raise ValueError("Nonfinite physical ego longitudinal speed.")
    return {
        "sim_time_s": float(native.time), "ego_speed_mps": speed,
        "lane_index": str(ego.lane_index[2]), "collision": bool(ego.crashed),
        "occupied_lanes": "|".join(map(str, sample.occupied_lanes)) or "none",
        "ttc_s": sample.ttc_s, "thw_s": sample.thw_s,
        "ttc_applicable": sample.ttc_s is not None,
        "thw_applicable": sample.thw_s is not None,
        "ttc_exposure": sample.ttc_exposure, "thw_exposure": sample.thw_exposure,
        "ttc_reason": sample.ttc_reason, "thw_reason": sample.thw_reason,
        "lane_transition": sample.lane_transition,
    }


def summarize_episode(steps, *, initial_lane, start_time_s, ttc_threshold_s, thw_threshold_s):
    """Summarize all post-step samples, including the final transition once.

    Non-closing leader states enter TTC exposure without a numeric TTC. At the
    fixed 1-Hz policy frequency, arithmetic post-step mean speed is used.
    Lane changes count occupied lane-index transitions, including the first
    transition from the reset lane; commands and target-lane changes do not count.
    """
    if not steps:
        raise ValueError("An episode must contain at least one transition.")
    if any(row["terminated"] or row["truncated"] for row in steps[:-1]):
        raise ValueError("Final transition must be sampled exactly once.")
    last = steps[-1]
    if not (last["terminated"] or last["truncated"]):
        raise ValueError("Episode is incomplete: neither terminated nor truncated.")
    for i, row in enumerate(steps):
        previous = start_time_s if i == 0 else steps[i - 1]["sim_time_s"]
        if row["sim_time_s"] <= previous:
            raise ValueError("Simulation times must increase at each decision sample.")
        if not isfinite(row["ego_speed_mps"]):
            raise ValueError("Speed samples must be finite.")
        if not isclose(row["sim_time_s"] - previous, row["decision_interval_s"]) or not isclose(row["decision_interval_s"], steps[0]["decision_interval_s"]):
            raise ValueError("Decision samples must use one consistent policy interval.")
    collision = any(row["collision"] for row in steps)
    reason = "collision" if collision else ("terminated_and_truncated" if last["terminated"] and last["truncated"]
                                          else "terminated" if last["terminated"] else "time_limit")
    lane_changes, lane = 0, str(initial_lane)
    for row in steps:
        if row["lane_index"] != lane:
            lane_changes += 1
            lane = row["lane_index"]
    result = {
        "collision": collision, "terminated": bool(last["terminated"]),
        "truncated": bool(last["truncated"]), "completion_reason": reason,
        "episode_duration_s": last["sim_time_s"] - start_time_s,
        "mean_speed_mps": sum(row["ego_speed_mps"] for row in steps) / len(steps),
        "lane_changes": lane_changes, "total_samples": len(steps),
        "decision_interval_s": steps[0]["decision_interval_s"],
        "ttc_threshold_s": ttc_threshold_s, "thw_threshold_s": thw_threshold_s,
    }
    for name, threshold in (("ttc", ttc_threshold_s), ("thw", thw_threshold_s)):
        if threshold is None or not isfinite(threshold) or threshold <= 0:
            raise ValueError("Low-margin fractions require an explicitly approved positive threshold.")
        values = [row[f"{name}_s"] for row in steps if row[f"{name}_s"] is not None]
        if any(not isfinite(value) or value < 0 for value in values):
            raise ValueError("Applicable safety samples must be finite and nonnegative.")
        count = len(values)
        exposure = sum(row[f"{name}_exposure"] for row in steps)
        low_count = sum(value < threshold for value in values)
        result.update({f"min_{name}_s": min(values) if count else None,
                       f"{name}_valid_samples": count, f"low_{name}_samples": low_count,
                       f"{name}_exposure_samples": exposure,
                       f"low_{name}_fraction": low_count / exposure if exposure else None})
        for status in SAFETY_STATUSES:
            result[f"{name}_status_{status}_samples"] = sum(row[f"{name}_reason"] == status for row in steps)
    return result
