"""Configuration-only tests; fixture constants are synthetic, not approvals."""

from copy import deepcopy

import pytest

from highway_rl.config import ConfigError, load_config, output_root, validate_run, validate_structure, validate_completeness
from highway_rl.environment import create_environment, make_run_environment


def test_yaml_pending_structure_and_native_snapshot(pending_config):
    validate_structure(pending_config)
    assert pending_config["execution"]["authorized"] is False
    assert pending_config["training"]["training_seeds"] is None
    assert pending_config["ppo"]["hyperparameters"] is None
    for name in ("ttc", "thw"):
        assert all(value is None for value in pending_config["reward"][name].values())


@pytest.mark.parametrize("treatment", ["M0", "M1", "M2"])
def test_execution_guard_runs_first(pending_config, treatment):
    with pytest.raises(ConfigError, match="execution.authorized"):
        validate_run(pending_config, treatment, 11, purpose="train")
    with pytest.raises(ConfigError, match="execution.authorized"):
        make_run_environment(pending_config, treatment)


def test_legacy_factory_is_guarded_before_implicit_reset():
    with pytest.raises(ConfigError, match="execution.authorized"):
        create_environment("configs/experiment.yaml")


def test_authorization_alone_does_not_select_pending_values(pending_config):
    pending_config["execution"]["authorized"] = True
    with pytest.raises(ConfigError, match="geometry"):
        validate_run(pending_config, "M0", 11, purpose="train", timesteps=4)


def test_valid_synthetic_short_run(synthetic_config):
    assert validate_run(synthetic_config, "M0", 11, purpose="train", timesteps=4) == 4


@pytest.mark.parametrize("section,key,value,message", [
    ("training", "approved", False, "training.approved"),
    ("training", "training_seeds", [], "seed list"),
    ("training", "training_seeds", [11, 11], "duplicate"),
    ("evaluation", "validation_scenario_seeds", [11, 102], "disjoint"),
    ("evaluation", "final_scenario_seeds", [101, 202], "disjoint"),
    ("evaluation", "validation_episodes", 1, "list length"),
    ("ppo", "n_envs", 2, "n_envs=1"),
    ("ppo", "hyperparameters", None, "hyperparameters"),
    ("ppo", "device", None, "device"),
    ("evaluation", "ttc_threshold_s", None, "ttc_threshold_s"),
    ("evaluation", "thw_threshold_s", float("nan"), "thw_threshold_s"),
    ("training", "checkpoint_selection", "best_reward", "final_step"),
])
def test_invalid_settings_fail_early(synthetic_config, section, key, value, message):
    synthetic_config[section][key] = value
    with pytest.raises(ConfigError, match=message):
        validate_run(synthetic_config, "M0", 11, purpose="train", timesteps=4)


@pytest.mark.parametrize("override,message", [(None, "explicit --timesteps"), (6, "limit"), (3, "multiple"), (0, "finite")])
def test_short_override_is_bounded_and_rollout_aligned(synthetic_config, override, message):
    with pytest.raises(ConfigError, match=message):
        validate_run(synthetic_config, "M0", 11, purpose="train", timesteps=override)


def test_final_split_is_separately_gated(synthetic_config):
    with pytest.raises(ConfigError, match="Held-out"):
        validate_run(synthetic_config, "M0", 11, purpose="evaluate", split="final")
    synthetic_config["execution"].update(mode="experiment", integration_verified=True)
    synthetic_config["evaluation"].update(protocol_frozen=True, final_authorized=True)
    assert validate_run(synthetic_config, "M0", 11, purpose="evaluate", split="final") == 4
    with pytest.raises(ConfigError, match="only allowed"):
        validate_run(synthetic_config, "M0", 11, purpose="train", timesteps=2)


def test_shared_environment_cannot_drift(synthetic_config):
    synthetic_config["environment"]["config"]["lanes_count"] = 3
    with pytest.raises(ConfigError, match="complete installed"):
        validate_structure(synthetic_config)


def test_missing_required_field_and_invalid_yaml(tmp_path, pending_config):
    del pending_config["ppo"]
    with pytest.raises(ConfigError, match="required field: ppo"):
        validate_structure(pending_config)
    path = tmp_path / "SYNTHETIC.yaml"
    path.write_text("- a\n- b\n", encoding="utf-8")
    with pytest.raises(ConfigError, match="mapping"):
        load_config(path)


def test_relative_output_root_is_anchored_to_repository(pending_config, tmp_path):
    assert output_root(pending_config, tmp_path / "configs" / "experiment.yaml") == tmp_path / "results"


def test_experiment_requires_actual_integration_approval(synthetic_config):
    synthetic_config["execution"]["mode"] = "experiment"
    with pytest.raises(ConfigError, match="integration verification"):
        validate_run(synthetic_config, "M0", 11, purpose="train")


def test_legacy_geometry_cannot_silently_override_canonical_settings(synthetic_config):
    synthetic_config["reward"]["leader_selection"] = "target_lane"
    with pytest.raises(ConfigError, match="Legacy"):
        validate_structure(synthetic_config)


@pytest.mark.parametrize("treatment", ["M0", "M1", "M2"])
def test_selected_science_is_complete_without_execution_permission(selected_config, treatment):
    assert validate_completeness(selected_config, treatment) == 204800
    assert selected_config["execution"]["authorized"] is False
    with pytest.raises(ConfigError, match="execution.authorized"):
        validate_run(selected_config, treatment, 11, purpose="train")


def test_selected_table_a_b_c_values(selected_config):
    config = selected_config
    assert config["training"]["training_seeds"] == [11, 22, 33]
    assert config["training"]["total_timesteps"] == 100 * config["ppo"]["hyperparameters"]["n_steps"] == 204800
    assert config["evaluation"]["eval_frequency"] == 20480
    assert config["evaluation"]["validation_scenario_seeds"] == list(range(1000, 1020))
    assert config["evaluation"]["final_scenario_seeds"] == list(range(2000, 2100))
    assert config["reward"]["ttc"]["threshold_s"] == 2
    assert config["evaluation"]["ttc_threshold_s"] == 1.5
    assert config["reward"]["thw"]["threshold_s"] == config["evaluation"]["thw_threshold_s"] == 3
    assert config["training"]["short_run_max_timesteps"] == 2048
    assert config["training"]["checkpoint_frequency"] == 0


@pytest.mark.parametrize("field", ["method_id", "metric_version", "source_specification", "references"])
def test_source_and_method_fields_are_required(selected_config, field):
    del selected_config[field]
    with pytest.raises(ConfigError):
        validate_completeness(selected_config, "M2")


@pytest.mark.parametrize("measure,key,value", [("ttc", "threshold_s", 0), ("ttc", "penalty_weight", -0.1),
                                              ("thw", "penalty_weight", 2), ("thw", "shape", "other"),
                                              ("ttc", "reference", "unknown")])
def test_invalid_selected_reward_parameters(selected_config, measure, key, value):
    selected_config["reward"][measure][key] = value
    with pytest.raises(ConfigError):
        validate_completeness(selected_config, "M2")
