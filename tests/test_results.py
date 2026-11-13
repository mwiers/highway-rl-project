"""Synthetic storage and seed-first aggregation confined to tmp_path."""

from copy import deepcopy
import csv
import json
from math import sqrt

import pytest

from conftest import synthetic_episode, synthetic_identity, synthetic_steps
from highway_rl.results import (EPISODE_SCHEMA, STEP_SCHEMA, aggregate_episodes, config_hash,
                                export_aggregation, method_hash, read_csv, reserve_run,
                                read_run_evaluation, write_csv, write_json)


def test_typed_csv_and_json_roundtrip_preserve_missingness(tmp_path):
    identity = synthetic_identity()
    steps = [{**identity, **row} for row in synthetic_steps(ttc=None)]
    path = tmp_path / "SYNTHETIC_steps.csv"
    write_csv(path, steps, STEP_SCHEMA)
    assert read_csv(path, STEP_SCHEMA) == steps
    episodes = [synthetic_episode(ttc=None)]
    path = tmp_path / "SYNTHETIC_episodes.csv"
    write_csv(path, episodes, EPISODE_SCHEMA)
    assert read_csv(path, EPISODE_SCHEMA) == episodes
    assert "None" not in path.read_text(encoding="utf-8")
    write_json(tmp_path / "SYNTHETIC.json", episodes)
    assert json.loads((tmp_path / "SYNTHETIC.json").read_text()) == episodes


def test_no_overwrites_or_nan(tmp_path):
    path = tmp_path / "SYNTHETIC.csv"
    records = [synthetic_episode()]
    write_csv(path, records, EPISODE_SCHEMA)
    original = path.read_bytes()
    with pytest.raises(FileExistsError):
        write_csv(path, records, EPISODE_SCHEMA)
    assert path.read_bytes() == original
    write_json(tmp_path / "SYNTHETIC.json", {"synthetic": True})
    with pytest.raises(FileExistsError):
        write_json(tmp_path / "SYNTHETIC.json", {})
    with pytest.raises(ValueError):
        write_json(tmp_path / "bad.json", {"value": float("nan")})
    assert not (tmp_path / "bad.json").exists()


@pytest.mark.parametrize("key,value", [("scenario_seed", None), ("training_seed", True), ("mean_speed_mps", float("inf")), ("low_ttc_fraction", 0.25), ("ttc_valid_samples", 4)])
def test_schema_refuses_bad_values_before_writing(tmp_path, key, value):
    row = synthetic_episode()
    row[key] = value
    with pytest.raises(ValueError):
        write_csv(tmp_path / "bad.csv", [row], EPISODE_SCHEMA)
    assert not (tmp_path / "bad.csv").exists()


def test_seed_first_aggregation_and_missing_coverage(tmp_path):
    records = [synthetic_episode(seed=11, scenario=201, episode=0, collision=True),
               synthetic_episode(seed=11, scenario=202, episode=1),
               synthetic_episode(seed=22, scenario=201, episode=0, ttc=None, thw=None),
               synthetic_episode(seed=22, scenario=202, episode=1, ttc=None, thw=None)]
    seeds, summaries = aggregate_episodes(reversed(records))
    assert [row["training_seed"] for row in seeds] == [11, 22]
    summary = summaries[0]
    assert summary["n_training_seeds"] == 2 and summary["n_episodes"] == 4
    assert summary["collision_rate_mean"] == 0.25
    assert summary["collision_rate_sd"] == pytest.approx(sqrt(0.125))
    assert summary["low_ttc_fraction_n"] == 1
    assert summary["low_ttc_fraction_sd"] is None
    assert seeds[0]["ttc_coverage"] == 1.0
    assert seeds[1]["ttc_valid_samples"] == 0
    assert seeds[1]["low_ttc_fraction"] is None
    assert seeds[1]["ttc_valid_episodes"] == 0
    export_aggregation(records, tmp_path / "SYNTHETIC_summaries")
    assert (tmp_path / "SYNTHETIC_summaries/report_table.md").is_file()
    assert "sample SD" in (tmp_path / "SYNTHETIC_summaries/report_table.md").read_text(encoding="utf-8")
    with (tmp_path / "SYNTHETIC_summaries/report_table.csv").open(encoding="utf-8", newline="") as stream:
        report_rows = list(csv.DictReader(stream))
    assert len(report_rows) == 1  # One compact row per treatment, not per metric.
    assert report_rows[0]["collision_rate"] == "0.25 ± 0.3536 [2/2]"


def test_duplicate_or_unpaired_scenarios_are_refused():
    row = synthetic_episode()
    with pytest.raises(ValueError, match="Duplicate"):
        aggregate_episodes([row, row])
    with pytest.raises(ValueError, match="same ordered"):
        aggregate_episodes([row, synthetic_episode(seed=22, scenario=202)])


def test_config_fingerprint_and_run_reservation(synthetic_config, tmp_path):
    altered = deepcopy(synthetic_config)
    altered["evaluation"]["final_authorized"] = True
    assert config_hash(altered) != config_hash(synthetic_config)
    assert method_hash(altered) == method_hash(synthetic_config)
    altered["evaluation"]["ttc_threshold_s"] = 9  # TEST ONLY, genuine method change.
    assert method_hash(altered) != method_hash(synthetic_config)
    run, model_id = reserve_run(tmp_path / "SYNTHETIC", synthetic_config, "M0", 11)
    assert run.parts[-3:] == ("verification", "M0", "seed_11")
    assert model_id.startswith("M0_seed_11_")
    with pytest.raises(FileExistsError):
        reserve_run(tmp_path / "SYNTHETIC", synthetic_config, "M0", 11)


def test_record_provenance_matches_manifests(tmp_path):
    record = synthetic_episode()
    record["run_kind"] = "experiment"  # Synthetic provenance-validation fixture, temp only.
    manifest = {**{k: record[k] for k in ("model_id", "treatment", "training_seed", "config_hash")},
                "method_hash": "SYNTHETIC_METHOD", "status": "complete"}
    evaluation = {"status": "complete", "checkpoint_id": "final", "actual_timesteps": 4,
                  "training_config_hash": record["config_hash"], "method_hash": "SYNTHETIC_METHOD",
                  "scenario_seeds": [201]}
    path = tmp_path / "SYNTHETIC" / "episodes.csv"
    write_csv(path, [record], EPISODE_SCHEMA)
    write_json(path.parent / "evaluation_manifest.json", evaluation)
    assert read_run_evaluation(path, manifest, "final") == [record]
    manifest["training_seed"] = 22
    with pytest.raises(ValueError, match="training_seed"):
        read_run_evaluation(path, manifest, "final")


def test_csv_rejects_extra_row_fields(tmp_path):
    path = tmp_path / "SYNTHETIC.csv"
    write_csv(path, [synthetic_episode()], EPISODE_SCHEMA)
    lines = path.read_text(encoding="utf-8").splitlines()
    path.write_text(lines[0] + "\n" + lines[1] + ",extra\n", encoding="utf-8")
    with pytest.raises(ValueError, match="row width"):
        read_csv(path, EPISODE_SCHEMA)


def test_nonclosing_exposure_is_not_missing_or_a_closing_only_denominator(tmp_path):
    rows = [synthetic_episode(seed=seed, ttc=None) for seed in (11, 22, 33)]
    path = tmp_path / "SYNTHETIC_nonclosing.csv"
    write_csv(path, rows, EPISODE_SCHEMA)
    seeds, treatments = aggregate_episodes(read_csv(path, EPISODE_SCHEMA))
    assert all(seed["ttc_exposure_samples"] == 2 and seed["ttc_valid_samples"] == 0 for seed in seeds)
    assert treatments[0]["low_ttc_fraction_mean"] == treatments[0]["low_ttc_fraction_sd"] == 0
    assert treatments[0]["low_ttc_fraction_n"] == 3
    assert treatments[0]["mean_min_ttc_s_mean"] is None
    assert treatments[0]["ttc_status_not_closing_samples"] == 6


def test_old_schema_cannot_be_silently_reinterpreted(tmp_path):
    row = synthetic_episode()
    row["config_version"] = 2
    with pytest.raises(ValueError, match="old denominator"):
        write_csv(tmp_path / "SYNTHETIC_old.csv", [row], EPISODE_SCHEMA)
