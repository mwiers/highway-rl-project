"""Typed CSV/JSON storage, run provenance and seed-first aggregation."""

import argparse
from copy import deepcopy
import csv
from datetime import datetime, timezone
import hashlib
from importlib import metadata
import json
from math import isfinite
import os
from pathlib import Path
import platform
import statistics
import subprocess

from .config import CONFIG_VERSION, METHOD_ID, METRIC_VERSION, load_config, output_root
from .safety import SAFETY_STATUSES

IDENTITY_SCHEMA = {
    "model_id": str, "treatment": str, "training_seed": int, "scenario_seed": int,
    "episode_id": int, "evaluation_split": str, "checkpoint_id": str,
    "timesteps": int, "config_version": int, "config_hash": str, "run_kind": str,
    "method_id": str, "metric_version": str,
}
STEP_SCHEMA = {**IDENTITY_SCHEMA, "step_index": int, "sim_time_s": float,
               "decision_interval_s": float, "ego_speed_mps": float, "lane_index": str,
               "action": int, "collision": bool, "terminated": bool, "truncated": bool,
               "ttc_s": float, "thw_s": float, "ttc_applicable": bool, "thw_applicable": bool,
               "ttc_reason": str, "thw_reason": str, "lane_transition": bool,
               "occupied_lanes": str, "ttc_exposure": bool, "thw_exposure": bool,
               "native_reward": float, "ttc_penalty": float, "thw_penalty": float,
               "final_reward": float, "reward_context": str}
EPISODE_SCHEMA = {**IDENTITY_SCHEMA, "collision": bool, "terminated": bool, "truncated": bool,
                  "completion_reason": str, "episode_duration_s": float, "mean_speed_mps": float,
                  "lane_changes": int, "total_samples": int, "decision_interval_s": float,
                  "ttc_threshold_s": float, "thw_threshold_s": float,
                  "min_ttc_s": float, "min_thw_s": float,
                  "ttc_valid_samples": int, "thw_valid_samples": int,
                  "low_ttc_samples": int, "low_thw_samples": int,
                  "low_ttc_fraction": float, "low_thw_fraction": float}
EPISODE_SCHEMA.update({"ttc_exposure_samples": int, "thw_exposure_samples": int})
EPISODE_SCHEMA.update({f"{name}_status_{status}_samples": int for name in ("ttc", "thw") for status in SAFETY_STATUSES})
NULLABLE = {"ttc_s", "thw_s", "min_ttc_s", "min_thw_s", "low_ttc_fraction", "low_thw_fraction"}
METRICS = ("collision_rate", "mean_speed_mps", "episode_duration_s", "lane_changes",
           "mean_min_ttc_s", "mean_min_thw_s", "low_ttc_fraction", "low_thw_fraction",
           "ttc_coverage", "thw_coverage")


def config_hash(config):
    return hashlib.sha256(json.dumps(config, sort_keys=True, allow_nan=False).encode()).hexdigest()


def file_hash(path):
    """Hash a saved model without loading it or touching simulator state."""
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def method_hash(config):
    """Ignore permission/path changes, never changes to scientific settings."""
    methods = deepcopy(config)
    methods.pop("execution", None)
    methods.pop("output", None)
    for section in ("reward", "ppo", "training", "evaluation"):
        methods[section].pop("approved", None)
    methods["evaluation"].pop("final_authorized", None)
    methods["evaluation"].pop("protocol_frozen", None)
    methods["training"].pop("short_run_max_timesteps", None)
    return config_hash(methods)


def write_json(path, data):
    """Create a JSON artifact exclusively; None remains null, NaN is rejected."""
    payload = json.dumps(data, indent=2, sort_keys=True, allow_nan=False)
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("x", encoding="utf-8") as stream:
        stream.write(payload + "\n")


def update_manifest(path, data):
    """Replace only the known manifest of a previously reserved run."""
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(path)
    temporary = path.with_suffix(".json.tmp")
    write_json(temporary, data)
    temporary.replace(path)


def validate_rows(rows, schema):
    if not rows:
        raise ValueError("No records were supplied.")
    for row in rows:
        if set(row) != set(schema):
            raise ValueError(f"CSV schema mismatch: missing={set(schema) - set(row)}, extra={set(row) - set(schema)}")
        for key, kind in schema.items():
            value = row[key]
            if value is None and key in NULLABLE:
                continue
            if (kind is float and (isinstance(value, bool) or not isinstance(value, (int, float)) or not isfinite(value))
                    or kind is int and (isinstance(value, bool) or not isinstance(value, int))
                    or kind is bool and not isinstance(value, bool)
                    or kind is str and (not isinstance(value, str) or not value)):
                raise ValueError(f"Invalid {key}: {value!r}")
        if row["treatment"] not in ("M0", "M1", "M2") or row["evaluation_split"] not in ("validation", "final"):
            raise ValueError("Invalid treatment or evaluation split.")
        if row["run_kind"] not in ("synthetic", "verification", "experiment"):
            raise ValueError("run_kind must identify synthetic, verification or experiment provenance.")
        if any(row[name] < 0 for name in ("training_seed", "scenario_seed", "episode_id", "timesteps")):
            raise ValueError("Identifiers/steps cannot be negative.")
        if row["config_version"] != CONFIG_VERSION or row["method_id"] != METHOD_ID or row["metric_version"] != METRIC_VERSION:
            raise ValueError("Unsupported result config/schema/method version; old denominator semantics cannot be pooled.")
        for name in ("ttc", "thw"):
            if schema is STEP_SCHEMA:
                applicable = row[f"{name}_s"] is not None
                if row[f"{name}_applicable"] != applicable or (applicable and row[f"{name}_s"] < 0):
                    raise ValueError("Safety applicability/value mismatch.")
                if row[f"{name}_reason"] not in SAFETY_STATUSES:
                    raise ValueError("Unknown safety status.")
                if applicable and not row[f"{name}_exposure"]:
                    raise ValueError("Finite safety margins require an exposure opportunity.")
                if row[f"{name}_reason"] == "not_closing" and (name != "ttc" or applicable or not row["ttc_exposure"]):
                    raise ValueError("not_closing TTC must be missing but included in exposure.")
            if schema is EPISODE_SCHEMA:
                valid, low, total = row[f"{name}_valid_samples"], row[f"low_{name}_samples"], row["total_samples"]
                exposure = row[f"{name}_exposure_samples"]
                if not 0 <= low <= valid <= exposure <= total or total <= 0:
                    raise ValueError("Invalid applicable sample denominator.")
                expected = low / exposure if exposure else None
                if row[f"low_{name}_fraction"] != expected or (row[f"min_{name}_s"] is None) != (valid == 0):
                    raise ValueError("Safety fraction/minimum does not match applicability counts.")
                if row[f"min_{name}_s"] is not None and row[f"min_{name}_s"] < 0:
                    raise ValueError("Valid safety minima must be nonnegative.")
                counts = [row[f"{name}_status_{status}_samples"] for status in SAFETY_STATUSES]
                if any(count < 0 for count in counts) or sum(counts) != total:
                    raise ValueError("Safety status counts must partition all policy samples.")
                finite = row[f"{name}_status_valid_samples"] + row[f"{name}_status_overlap_samples"]
                opportunities = finite + (row["ttc_status_not_closing_samples"] if name == "ttc" else 0)
                if finite != valid or opportunities != exposure:
                    raise ValueError("Finite and exposure counts do not match safety statuses.")


def write_csv(path, rows, schema):
    rows = list(rows)
    validate_rows(rows, schema)
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("x", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(schema))
        writer.writeheader()
        writer.writerows({key: int(value) if isinstance(value, bool) else value for key, value in row.items()} for row in rows)


def read_csv(path, schema):
    with Path(path).open(newline="", encoding="utf-8") as stream:
        reader = csv.DictReader(stream)
        if reader.fieldnames != list(schema):
            raise ValueError("CSV header/order differs from the versioned schema.")
        rows = []
        for raw in reader:
            if None in raw or any(value is None for value in raw.values()):
                raise ValueError("CSV row width differs from its schema.")
            row = {}
            for key, kind in schema.items():
                value = raw[key]
                if value == "" and key in NULLABLE:
                    row[key] = None
                elif kind is bool:
                    if value not in ("0", "1"):
                        raise ValueError("CSV booleans must be 0 or 1.")
                    row[key] = value == "1"
                else:
                    row[key] = kind(value)
            rows.append(row)
    validate_rows(rows, schema)
    return rows


def reserve_run(root, config, treatment, seed):
    """A run/seed directory is never reused, including after failure."""
    kind = config["execution"]["mode"]
    directory = Path(root) / ("verification" if kind == "verification" else "runs") / treatment / f"seed_{seed}"
    directory.mkdir(parents=True, exist_ok=False)
    return directory, f"{treatment}_seed_{seed}_{config_hash(config)[:12]}"


def provenance(config, repo):
    """Read versions/source/hardware only; this never constructs an environment."""
    packages = {}
    for name in ("highway-env", "gymnasium", "stable-baselines3", "torch", "numpy", "pandas", "matplotlib", "PyYAML", "pytest", "setuptools"):
        try:
            packages[name] = metadata.version(name)
        except metadata.PackageNotFoundError:
            packages[name] = None
    command = ["git", "-c", f"safe.directory={Path(repo).resolve().as_posix()}"]
    def git(*args):
        result = subprocess.run([*command, *args], cwd=repo, capture_output=True, text=True, check=False)
        return result.stdout.strip() if result.returncode == 0 else None
    return {"created_at_utc": datetime.now(timezone.utc).isoformat(), "python": platform.python_version(),
            "platform": platform.platform(), "processor": platform.processor(), "logical_cpus": os.cpu_count(),
            "packages": packages, "source_commit": git("rev-parse", "HEAD"),
            "source_dirty": bool(git("status", "--porcelain")), "config_hash": config_hash(config)}


def aggregate_episodes(rows):
    """Estimate within each trained seed first, then mean/sample SD of seeds.

    Exposure fractions pool applicable decision samples within one policy only.
    Minimum columns are means of per-episode minima, with valid episode counts.
    Pairing is verified by ordered scenario lists, not future traffic trajectories.
    """
    rows = list(rows)
    validate_rows(rows, EPISODE_SCHEMA)
    if len({r["config_hash"] for r in rows}) != 1 or len({r["run_kind"] for r in rows}) != 1:
        raise ValueError("Do not mix different configuration hashes or run kinds.")
    groups = {}
    for row in rows:
        key = (row["evaluation_split"], row["checkpoint_id"], row["timesteps"], row["treatment"], row["training_seed"])
        groups.setdefault(key, []).append(row)
    paired = {}
    seed_rows = []
    for key, episodes in sorted(groups.items()):
        episodes.sort(key=lambda row: row["episode_id"])
        scenarios = [r["scenario_seed"] for r in episodes]
        if len(set(scenarios)) != len(scenarios) or [r["episode_id"] for r in episodes] != list(range(len(episodes))):
            raise ValueError("Duplicate/missing episodes or scenario seeds within a policy checkpoint.")
        if len({r["model_id"] for r in episodes}) != 1:
            raise ValueError("One training seed must identify exactly one trained policy.")
        pairing_key = key[:3]
        if pairing_key in paired and paired[pairing_key] != scenarios:
            raise ValueError("Policies must use the same ordered scenario seed list.")
        paired[pairing_key] = scenarios
        first = episodes[0]
        seed = {name: first[name] for name in ("treatment", "training_seed", "model_id", "evaluation_split", "checkpoint_id", "timesteps", "config_hash", "config_version", "run_kind", "method_id", "metric_version")}
        seed["episodes"] = len(episodes)
        seed["collision_rate"] = sum(r["collision"] for r in episodes) / len(episodes)
        for metric in ("mean_speed_mps", "episode_duration_s", "lane_changes"):
            seed[metric] = statistics.mean(r[metric] for r in episodes)
        total = sum(r["total_samples"] for r in episodes)
        seed["total_samples"] = total
        for name in ("ttc", "thw"):
            thresholds = {r[f"{name}_threshold_s"] for r in rows}
            if len(thresholds) != 1:
                raise ValueError("All policies must share evaluation thresholds.")
            seed[f"{name}_threshold_s"] = thresholds.pop()
            valid = sum(r[f"{name}_valid_samples"] for r in episodes)
            exposure = sum(r[f"{name}_exposure_samples"] for r in episodes)
            low = sum(r[f"low_{name}_samples"] for r in episodes)
            minima = [r[f"min_{name}_s"] for r in episodes if r[f"min_{name}_s"] is not None]
            seed[f"{name}_valid_samples"] = valid
            seed[f"{name}_exposure_samples"] = exposure
            seed[f"low_{name}_samples"] = low
            for status in SAFETY_STATUSES:
                seed[f"{name}_status_{status}_samples"] = sum(r[f"{name}_status_{status}_samples"] for r in episodes)
            seed[f"{name}_valid_episodes"] = len(minima)
            seed[f"mean_min_{name}_s"] = statistics.mean(minima) if minima else None
            seed[f"low_{name}_fraction"] = low / exposure if exposure else None
            seed[f"{name}_coverage"] = exposure / total
        seed_rows.append(seed)
    treatment_groups = {}
    for row in seed_rows:
        key = (row["evaluation_split"], row["checkpoint_id"], row["timesteps"], row["treatment"])
        treatment_groups.setdefault(key, []).append(row)
    summaries = []
    for key, seeds in sorted(treatment_groups.items()):
        summary = dict(zip(("evaluation_split", "checkpoint_id", "timesteps", "treatment"), key))
        summary.update({"n_training_seeds": len(seeds), "n_episodes": sum(r["episodes"] for r in seeds),
                        "config_hash": seeds[0]["config_hash"], "run_kind": seeds[0]["run_kind"],
                        "method_id": seeds[0]["method_id"], "metric_version": seeds[0]["metric_version"],
                        "ttc_threshold_s": seeds[0]["ttc_threshold_s"], "thw_threshold_s": seeds[0]["thw_threshold_s"]})
        for metric in METRICS:
            values = [r[metric] for r in seeds if r[metric] is not None]
            summary[f"{metric}_mean"] = statistics.mean(values) if values else None
            summary[f"{metric}_sd"] = statistics.stdev(values) if len(values) > 1 else None
            summary[f"{metric}_n"] = len(values)
        summary["total_samples"] = sum(row["total_samples"] for row in seeds)
        for name in ("ttc", "thw"):
            for suffix in ("valid_samples", "exposure_samples", "valid_episodes", *[f"status_{status}_samples" for status in SAFETY_STATUSES]):
                summary[f"{name}_{suffix}"] = sum(row[f"{name}_{suffix}"] for row in seeds)
            summary[f"low_{name}_samples"] = sum(row[f"low_{name}_samples"] for row in seeds)
        summaries.append(summary)
    return seed_rows, summaries


def export_aggregation(rows, directory):
    seeds, summaries = aggregate_episodes(rows)
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=False)
    def formatted(summary, metric):
        mean, sd = summary[f"{metric}_mean"], summary[f"{metric}_sd"]
        mean_text = "NA" if mean is None else f"{mean:.4g}"
        sd_text = "NA" if sd is None else f"{sd:.4g}"
        return f"{mean_text} ± {sd_text} [{summary[f'{metric}_n']}/{summary['n_training_seeds']}]"
    report = [{"treatment": summary["treatment"], "n_training_seeds": summary["n_training_seeds"],
               "n_episodes": summary["n_episodes"],
               **{metric: formatted(summary, metric) for metric in METRICS}} for summary in summaries]
    for filename, data in (("seed_level.csv", seeds), ("treatment_summary.csv", summaries), ("report_table.csv", report)):
        with (directory / filename).open("x", newline="", encoding="utf-8") as stream:
            writer = csv.DictWriter(stream, fieldnames=list(data[0]))
            writer.writeheader()
            writer.writerows(data)
    lines = (["SYNTHETIC TEST DATA — not experimental findings.", ""] if seeds[0]["run_kind"] == "synthetic" else []) + [
             "Training-seed mean ± sample SD [seeds with value / all trained seeds] (NA = unavailable; SD needs >=2 seeds).",
             "Safety minima are means of applicable episode minima; coverage and valid counts remain in seed_level.csv.",
             "Low TTC uses eligible-leader/valid-geometry exposure, including non-closing states; low THW uses positive-speed leader exposure.",
             f"Thresholds: TTC {summaries[0]['ttc_threshold_s']} s; THW {summaries[0]['thw_threshold_s']} s.",
             "", "| Treatment | Trained seeds | " + " | ".join(METRICS) + " |",
             "|---|---:|" + "---|" * len(METRICS)]
    for summary in summaries:
        lines.append(f"| {summary['treatment']} | {summary['n_training_seeds']} | " + " | ".join(formatted(summary, metric) for metric in METRICS) + " |")
    (directory / "report_table.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    return seeds, summaries


def load_saved_episodes(root, split, config=None):
    """Read completed experiment runs only, never verification/synthetic artifacts."""
    rows = []
    for run in sorted((Path(root) / "runs").glob("*/seed_*")):
        manifest = json.loads((run / "manifest.json").read_text(encoding="utf-8"))
        path = run / ("final" if split == "final" else "validation/final") / "episodes.csv"
        if not path.exists():
            continue
        if manifest["status"] != "complete":
            raise ValueError(f"Run is not complete: {run}")
        if config is not None and manifest.get("method_hash") != method_hash(config):
            raise ValueError(f"Saved run differs from the selected scientific configuration: {run}")
        records = read_run_evaluation(path, manifest, split)
        rows.extend(records)
    if not rows:
        raise ValueError("No completed experimental episode files exist; nothing to export.")
    if config is not None:
        expected = {(treatment, seed) for treatment in ("M0", "M1", "M2") for seed in config["training"]["training_seeds"]}
        if {(row["treatment"], row["training_seed"]) for row in rows} != expected:
            raise ValueError("Report exports require the complete selected treatment/training-seed matrix.")
        for treatment, seed in expected:
            episodes = sorted((row for row in rows if (row["treatment"], row["training_seed"]) == (treatment, seed)),
                              key=lambda row: row["episode_id"])
            if [row["scenario_seed"] for row in episodes] != config["evaluation"][f"{split}_scenario_seeds"]:
                raise ValueError("Saved scenarios do not match the configured full evaluation split.")
            if any(row["timesteps"] != config["training"]["total_timesteps"] for row in episodes):
                raise ValueError("A report policy was not trained for the selected common full budget.")
            for row in episodes:
                if any(row[f"{measure}_threshold_s"] != config["evaluation"][f"{measure}_threshold_s"] for measure in ("ttc", "thw")):
                    raise ValueError("Saved evaluation thresholds differ from the configured common protocol.")
    return rows


def read_run_evaluation(path, manifest, split):
    """Cross-check saved CSV provenance against its training/evaluation manifests."""
    path = Path(path)
    evaluation = json.loads((path.parent / "evaluation_manifest.json").read_text(encoding="utf-8"))
    records = read_csv(path, EPISODE_SCHEMA)
    if manifest["status"] != "complete" or evaluation["status"] != "complete":
        raise ValueError("Incomplete training/evaluation artifacts cannot be summarized.")
    for row in records:
        for name in ("model_id", "treatment", "training_seed", "config_hash"):
            if row[name] != manifest[name]:
                raise ValueError(f"Record {name} does not match the training manifest.")
        if (row["run_kind"] != "experiment" or row["evaluation_split"] != split
                or row["checkpoint_id"] != evaluation["checkpoint_id"]
                or row["timesteps"] != evaluation["actual_timesteps"]
                or row["config_hash"] != evaluation["training_config_hash"]
                or manifest["method_hash"] != evaluation["method_hash"]):
            raise ValueError("Evaluation split/checkpoint/config provenance mismatch.")
    scenarios = [row["scenario_seed"] for row in sorted(records, key=lambda row: row["episode_id"])]
    if scenarios != evaluation["scenario_seeds"]:
        raise ValueError("Recorded scenarios do not match the complete ordered evaluation seed list.")
    return records


def main(argv=None):
    parser = argparse.ArgumentParser(description="Aggregate saved episode CSVs only; no simulation.")
    parser.add_argument("--config", required=True)
    parser.add_argument("--split", choices=("validation", "final"), default="final")
    args = parser.parse_args(argv)
    config = load_config(args.config)
    root = output_root(config, args.config)
    try:
        rows = load_saved_episodes(root, args.split, config)
        export_aggregation(rows, root / "summaries" / args.split)
    except (ValueError, OSError) as error:
        parser.exit(2, f"error: {error}\n")


if __name__ == "__main__":
    main()
