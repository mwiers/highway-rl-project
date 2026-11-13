"""PPO/CLI orchestration with canned environments and a mocked learning method."""

import json
from pathlib import Path
from unittest.mock import Mock

import pytest

from conftest import SyntheticEnvironment, SyntheticPredictor
from highway_rl import evaluate, train
from highway_rl.config import ConfigError
from highway_rl.results import EPISODE_SCHEMA, read_csv


@pytest.fixture
def synthetic_backend(monkeypatch):
    """No actual PPO construction, training or simulator is used by this backend."""
    environments, models = [], []
    def factory(config, treatment, **kwargs):
        assert treatment in ("M0", "M1", "M2")
        environment = SyntheticEnvironment()
        environments.append(environment)
        return environment
    class SyntheticPPO(SyntheticPredictor):
        def __init__(self, policy="MlpPolicy", env=None, **kwargs):
            super().__init__()
            self.env = env
            self.policy = "SYNTHETIC mocked policy; not trained"
            self.policy_argument = policy
            self.kwargs = kwargs
            self.num_timesteps = 0
            self.device = "cpu"
            self.logger = None
            models.append(self)

        def get_env(self):
            return self.env

        def set_logger(self, logger):
            self.logger = logger

        def learn(self, total_timesteps, callback, progress_bar):
            # Advance a COUNTER ONLY. Never call a simulator or optimize weights.
            callback.init_callback(self)
            for step in range(1, total_timesteps + 1):
                self.num_timesteps = step
                assert callback.on_step()
            self.logger.dump(self.num_timesteps)
            return self

        def save(self, path):
            path = Path(path)
            if path.suffix != ".zip":
                path = Path(str(path) + ".zip")
            path.parent.mkdir(parents=True, exist_ok=True)
            with path.open("xb") as stream:
                stream.write(b"SYNTHETIC MOCK FILE: NOT A TRAINED MODEL\n")
                stream.write(json.dumps({"num_timesteps": self.num_timesteps}).encode("utf-8"))

        @classmethod
        def load(cls, path, **kwargs):
            assert Path(path).read_bytes().startswith(b"SYNTHETIC")
            model = cls(**kwargs)
            model.num_timesteps = json.loads(Path(path).read_bytes().split(b"\n", 1)[1])["num_timesteps"]
            return model
    import stable_baselines3
    monkeypatch.setattr(stable_baselines3, "PPO", SyntheticPPO)
    monkeypatch.setattr(train, "PPO", SyntheticPPO)
    monkeypatch.setattr(train, "make_run_environment", factory)
    monkeypatch.setattr(evaluate, "make_run_environment", factory)
    return environments, models


@pytest.mark.parametrize("module,args", [
    (train, ["--treatment", "M0", "--seed", "11", "--timesteps", "4"]),
    (train, ["--all"]),
    (evaluate, ["--split", "final", "--all"]),
    (evaluate, ["--split", "validation", "--treatment", "M0", "--seed", "11"]),
])
def test_unauthorized_cli_never_constructs_or_writes(module, args, pending_config, tmp_path, monkeypatch, capsys):
    import yaml
    pending_config["output"]["root"] = str(tmp_path / "MUST_NOT_EXIST")
    path = tmp_path / "SYNTHETIC_pending.yaml"
    path.write_text(yaml.safe_dump(pending_config), encoding="utf-8")
    sentinel = Mock(side_effect=AssertionError("Authorization must fail first"))
    monkeypatch.setattr(module, "make_run_environment", sentinel)
    with pytest.raises(SystemExit) as error:
        module.main(["--config", str(path), *args])
    assert error.value.code == 2
    assert "execution.authorized" in capsys.readouterr().err
    sentinel.assert_not_called()
    assert not (tmp_path / "MUST_NOT_EXIST").exists()


def test_seed_wrapper_repeats_fake_action_streams():
    first = train.SeededTrainingEnvironment(SyntheticEnvironment(), 11, "SYNTHETIC_A", "M0")
    second = train.SeededTrainingEnvironment(SyntheticEnvironment(), 11, "SYNTHETIC_B", "M0")
    for reset_index in range(2):
        first.reset()
        second.reset()
        assert [first.action_space.sample() for _ in range(8)] == [second.action_space.sample() for _ in range(8)]
    assert first.env.resets == [11, None]
    first.close()
    second.close()


def test_common_evaluation_uses_ordered_seeds_and_post_step_samples(synthetic_config, synthetic_backend):
    environments, _ = synthetic_backend
    predictor = SyntheticPredictor()
    steps, episodes = evaluate.evaluate_policy(
        predictor, synthetic_config, treatment="M0", training_seed=11, model_id="SYNTHETIC",
        checkpoint_id="final", timesteps=4, training_config_hash="SYNTHETIC_HASH",
    )
    assert environments[0].resets == [101, 102]
    assert environments[0].steps == 4 and environments[0].closed
    assert predictor.predictions == [True] * 4
    assert [row["scenario_seed"] for row in episodes] == [101, 102]
    assert [row["sim_time_s"] for row in steps] == [1, 2, 1, 2]
    assert all(row["ttc_valid_samples"] == 2 for row in episodes)
    assert all(row["truncated"] and not row["collision"] for row in episodes)


def test_mocked_training_callback_checkpoint_manifest_and_reload(synthetic_config, synthetic_config_path, synthetic_backend):
    synthetic_config["training"]["checkpoint_frequency"] = 2  # TEST ONLY
    environments, models = synthetic_backend
    run = train.train_run(synthetic_config, synthetic_config_path, "M0", 11, timesteps=4)
    manifest = json.loads((run / "manifest.json").read_text())
    assert manifest["status"] == "complete"
    assert manifest["actual_timesteps"] == manifest["requested_timesteps"] == 4
    assert manifest["model_selection"] == "final_step"
    assert (run / "final_model.zip").is_file()
    assert (run / "config_snapshot.json").is_file()
    assert (run / "sb3/progress.csv").is_file()
    assert (run / "validation/step_2/episodes.csv").is_file()
    assert (run / "validation/final/episodes.csv").is_file()
    assert not (run / "validation/step_4").exists()
    assert len(manifest["checkpoints"]) == 2
    assert models[0].policy_argument == "MlpPolicy"
    assert models[0].kwargs["seed"] == 11
    assert models[0].kwargs["n_steps"] == 2
    assert models[0].kwargs["policy_kwargs"]["net_arch"] == {"pi": [4], "vf": [4]}
    assert len(environments) == 3 and all(env.closed for env in environments)
    assert environments[0] is not environments[1]  # Validation never uses training environment.
    evaluate.evaluate_run(synthetic_config, synthetic_config_path, "M0", 11, "validation")
    assert (run / "validation/replay_final/episodes.csv").is_file()
    with pytest.raises(FileExistsError):
        train.train_run(synthetic_config, synthetic_config_path, "M0", 11, timesteps=4)


def test_heldout_evaluation_mocked_only_after_protocol_freeze(synthetic_config, synthetic_config_path, synthetic_backend):
    synthetic_config["execution"].update(mode="experiment", integration_verified=True)
    synthetic_config["evaluation"]["protocol_frozen"] = True
    synthetic_config["evaluation"].update(protocol_frozen=True, final_authorized=True)
    run = train.train_run(synthetic_config, synthetic_config_path, "M0", 11)
    evaluate.evaluate_run(synthetic_config, synthetic_config_path, "M0", 11, "final")
    episodes = read_csv(run / "final/episodes.csv", EPISODE_SCHEMA)
    assert [row["scenario_seed"] for row in episodes] == [201, 202]
    assert all(row["timesteps"] == 4 for row in episodes)
    with pytest.raises(FileExistsError):
        evaluate.evaluate_run(synthetic_config, synthetic_config_path, "M0", 11, "final")


def test_failed_mock_training_closes_environment_and_records_error(synthetic_config, synthetic_config_path, synthetic_backend, monkeypatch):
    environments, _ = synthetic_backend
    def fail(*args, **kwargs):
        raise RuntimeError("SYNTHETIC training failure")
    monkeypatch.setattr(train.PPO, "learn", fail)
    with pytest.raises(RuntimeError, match="SYNTHETIC"):
        train.train_run(synthetic_config, synthetic_config_path, "M0", 11, timesteps=4)
    run = Path(synthetic_config["output"]["root"]) / "verification/M0/seed_11"
    manifest = json.loads((run / "manifest.json").read_text())
    assert manifest["status"] == "failed" and manifest["error_type"] == "RuntimeError"
    assert environments[0].closed
    assert not (run / "final_model.zip").exists()


def test_all_preflights_incomplete_treatments_before_partial_run(synthetic_config, tmp_path, monkeypatch):
    import yaml
    synthetic_config["execution"].update(mode="experiment", integration_verified=True)
    synthetic_config["evaluation"]["protocol_frozen"] = True
    synthetic_config["reward"]["ttc"]["reference"] = None  # TEST ONLY incomplete treatment.
    path = tmp_path / "SYNTHETIC.yaml"
    path.write_text(yaml.safe_dump(synthetic_config), encoding="utf-8")
    runner = Mock(side_effect=AssertionError("No partial matrix runs"))
    monkeypatch.setattr(train, "train_run", runner)
    with pytest.raises(SystemExit):
        train.main(["--config", str(path), "--all"])
    runner.assert_not_called()
    assert not Path(synthetic_config["output"]["root"]).exists()


def test_mocked_budget_overshoot_is_recorded_as_failure(synthetic_config, synthetic_config_path, synthetic_backend, monkeypatch):
    def overshoot(self, **kwargs):
        self.num_timesteps = 6  # TEST ONLY: approved synthetic budget is 4.
    monkeypatch.setattr(train.PPO, "learn", overshoot)
    with pytest.raises(RuntimeError, match="differ from approved budget"):
        train.train_run(synthetic_config, synthetic_config_path, "M0", 11, timesteps=4)
    run = Path(synthetic_config["output"]["root"]) / "verification/M0/seed_11"
    manifest = json.loads((run / "manifest.json").read_text())
    assert manifest["status"] == "failed" and manifest["actual_timesteps"] == 6
    assert not (run / "final_model.zip").exists()


def test_exact_selected_validation_schedule_uses_environment_steps(selected_config, tmp_path, monkeypatch):
    from types import SimpleNamespace
    saver = Mock()
    monkeypatch.setattr(train, "save_evaluation", saver)
    callback = train.ValidationCallback(selected_config, tmp_path / "SYNTHETIC", "M0", 11, "SYNTHETIC", 204800)
    callback.model = SimpleNamespace(logger=Mock())
    for boundary in range(20480, 204801, 20480):
        for actual_step in (boundary - 1, boundary, boundary + 1):
            callback.num_timesteps = actual_step
            assert callback._on_step()
    assert [call.kwargs["timesteps"] for call in saver.call_args_list] == list(range(20480, 204800, 20480))
    # The final 204800-step evaluation is performed after the final update by train_run.


def test_nine_mocked_policies_have_independent_construction_and_shared_settings(synthetic_config, tmp_path, synthetic_backend):
    import yaml
    environments, models = synthetic_backend
    synthetic_config["execution"].update(mode="experiment", integration_verified=True)
    synthetic_config["evaluation"]["protocol_frozen"] = True
    synthetic_config["training"]["training_seeds"] = [11, 22, 33]
    path = tmp_path / "configs" / "SYNTHETIC.yaml"
    path.parent.mkdir()
    path.write_text(yaml.safe_dump(synthetic_config), encoding="utf-8")
    train.main(["--config", str(path), "--all"])
    assert len(models) == len({id(model) for model in models}) == 9
    assert [model.kwargs["seed"] for model in models] == [11, 22, 33] * 3
    assert all(model.kwargs["n_steps"] == 2 for model in models)  # Canned TEST ONLY budget/rollout.
    assert all(env.closed for env in environments)
    root = Path(synthetic_config["output"]["root"]) / "runs"
    manifests = [json.loads(p.read_text()) for p in root.glob("*/seed_*/manifest.json")]
    assert len({manifest["model_id"] for manifest in manifests}) == 9
    assert all(manifest["model_selection"] == "final_step" and manifest["actual_timesteps"] == 4 for manifest in manifests)


def test_replay_is_guarded_before_loading_or_constructing(synthetic_config, synthetic_config_path, monkeypatch):
    factory = Mock(side_effect=AssertionError("No replay without explicit permission"))
    monkeypatch.setattr(evaluate, "make_run_environment", factory)
    with pytest.raises(ConfigError, match="replay_authorized"):
        evaluate.evaluate_run(synthetic_config, synthetic_config_path, "M0", 11, "validation", replay_scenario=101)
    factory.assert_not_called()


def test_authorized_replay_uses_only_native_fake_environment(synthetic_config, synthetic_backend):
    environments, _ = synthetic_backend
    synthetic_config["execution"]["replay_authorized"] = True  # TEST ONLY, in-memory copy.
    predictor = SyntheticPredictor()
    evaluate.replay_policy(predictor, synthetic_config, "M2", 11, "validation", 101)
    assert environments[0].resets == [101]
    assert environments[0].closed and environments[0].steps == 2
    assert predictor.predictions == [True, True]


def test_installed_ppo_untrained_save_load_predict_never_resets_or_steps(selected_config, tmp_path):
    """Use installed SB3 and real serialization, with no learning or environment calls."""
    import numpy as np
    from stable_baselines3 import PPO
    from stable_baselines3.common.monitor import Monitor
    from highway_rl.config import ppo_kwargs
    env = SyntheticEnvironment()
    env.reset = Mock(side_effect=AssertionError("Even synthetic reset is unnecessary for PPO construction"))
    env.step = Mock(side_effect=AssertionError("No environment stepping in this library check"))
    model = PPO("MlpPolicy", Monitor(env), seed=11, device="cpu", **ppo_kwargs(selected_config))
    try:
        observation = np.zeros((5, 5), dtype=np.float32)
        action, _ = model.predict(observation, deterministic=True)
        path = tmp_path / "SYNTHETIC_UNTRAINED_POLICY.zip"
        model.save(path)
        restored = PPO.load(path, device="cpu")
        repeated, _ = restored.predict(observation, deterministic=True)
        assert int(action) == int(repeated)
        assert model.num_timesteps == restored.num_timesteps == 0
        assert model.n_steps == 2048 and model.batch_size == 64
        assert model.policy.net_arch == {"pi": [64, 64], "vf": [64, 64]}
        env.reset.assert_not_called()
        env.step.assert_not_called()
    finally:
        model.get_env().close()


def test_final_matrix_preflight_fails_before_any_partial_evaluation(synthetic_config, synthetic_config_path, synthetic_backend, monkeypatch, capsys):
    synthetic_config["execution"].update(mode="experiment", integration_verified=True)
    synthetic_config["evaluation"].update(protocol_frozen=True, final_authorized=True)
    train.train_run(synthetic_config, synthetic_config_path, "M0", 11)
    import yaml
    synthetic_config_path.write_text(yaml.safe_dump(synthetic_config), encoding="utf-8")
    runner = Mock(side_effect=AssertionError("Must not evaluate the first model if a later model is absent"))
    monkeypatch.setattr(evaluate, "evaluate_run", runner)
    with pytest.raises(SystemExit) as error:
        evaluate.main(["--config", str(synthetic_config_path), "--split", "final", "--all"])
    assert error.value.code == 2
    assert "Missing completed training run for M0, seed 22" in capsys.readouterr().err
    runner.assert_not_called()
    assert not (Path(synthetic_config["output"]["root"]) / "runs/M0/seed_11/final").exists()


@pytest.mark.parametrize("problem", ["weights", "budget", "identity", "snapshot"])
def test_model_preflight_refuses_inconsistent_artifacts(synthetic_config, synthetic_config_path, synthetic_backend, problem):
    run = train.train_run(synthetic_config, synthetic_config_path, "M0", 11, timesteps=4)
    manifest = json.loads((run / "manifest.json").read_text())
    if problem == "weights":
        (run / "final_model.zip").write_bytes(b"SYNTHETIC changed weights")
    elif problem == "budget":
        manifest["actual_timesteps"] = 2
    elif problem == "identity":
        manifest["training_seed"] = 22
    else:
        (run / "config_snapshot.json").write_text("{}", encoding="utf-8")
    (run / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
    with pytest.raises(ConfigError):
        evaluate.validate_model_artifacts(synthetic_config, synthetic_config_path, "M0", 11)


def test_complete_nine_policy_900_episode_report_workflow_is_synthetic_only(synthetic_config, tmp_path, synthetic_backend, monkeypatch):
    """Exercise public train/evaluate/plot CLIs with fake learning and canned states."""
    import csv
    import yaml
    from highway_rl import plots
    environments, _ = synthetic_backend
    synthetic_config["execution"].update(mode="experiment", integration_verified=True)
    synthetic_config["evaluation"].update(protocol_frozen=True, final_authorized=True,
                                        validation_scenario_seeds=list(range(1000, 1020)), validation_episodes=20,
                                        final_scenario_seeds=list(range(2000, 2100)), final_episodes=100)
    synthetic_config["training"]["training_seeds"] = [11, 22, 33]
    path = tmp_path / "configs/SYNTHETIC_FINAL_WORKFLOW.yaml"
    path.parent.mkdir()
    path.write_text(yaml.safe_dump(synthetic_config), encoding="utf-8")
    train.main(["--config", str(path), "--all"])
    evaluate.main(["--config", str(path), "--split", "final", "--all", "--check"])
    evaluate.main(["--config", str(path), "--split", "final", "--all"])
    root = Path(synthetic_config["output"]["root"])
    episodes = [row for file in (root / "runs").glob("*/seed_*/final/episodes.csv") for row in read_csv(file, EPISODE_SCHEMA)]
    assert len(episodes) == 900
    for treatment in ("M0", "M1", "M2"):
        for seed in (11, 22, 33):
            rows = [row for row in episodes if (row["treatment"], row["training_seed"]) == (treatment, seed)]
            assert [row["scenario_seed"] for row in rows] == list(range(2000, 2100))
    # Label the canned-data CLI figure outputs visually as well as by their temp path.
    from matplotlib.figure import Figure
    from matplotlib.axes import Axes
    for owner, name in ((Figure, "suptitle"), (Axes, "set_title")):
        original = getattr(owner, name)
        def label_synthetic(self, label, *args, _original=original, **kwargs):
            return _original(self, "SYNTHETIC TEST DATA — " + label, *args, **kwargs)
        monkeypatch.setattr(owner, name, label_synthetic)
    plots.main(["--config", str(path)])
    assert len(list((root / "figures").glob("*.png"))) == 3
    with (root / "summaries/final/treatment_summary.csv").open(encoding="utf-8", newline="") as stream:
        summaries = list(csv.DictReader(stream))
    assert len(summaries) == 3
    assert all(row["n_training_seeds"] == "3" and row["n_episodes"] == "300" for row in summaries)
    assert all(env.closed for env in environments)


def test_readonly_final_check_reports_all_missing_models_with_execution_disabled(selected_config, tmp_path, capsys):
    import yaml
    selected_config["output"]["root"] = str(tmp_path / "SYNTHETIC_MISSING")
    path = tmp_path / "SYNTHETIC.yaml"
    path.write_text(yaml.safe_dump(selected_config), encoding="utf-8")
    with pytest.raises(SystemExit) as error:
        evaluate.main(["--config", str(path), "--split", "final", "--all", "--check"])
    output = capsys.readouterr().err
    assert error.value.code == 2
    assert output.count("Missing completed training run") == 9
    assert not Path(selected_config["output"]["root"]).exists()
    assert selected_config["execution"]["authorized"] is False


def test_readonly_final_check_never_accepts_short_verification_models(synthetic_config, synthetic_config_path, synthetic_backend, capsys):
    import yaml
    run = train.train_run(synthetic_config, synthetic_config_path, "M0", 11, timesteps=4)
    assert (run / "final_model.zip").exists()
    synthetic_config_path.write_text(yaml.safe_dump(synthetic_config), encoding="utf-8")
    with pytest.raises(SystemExit) as error:
        evaluate.main(["--config", str(synthetic_config_path), "--split", "final", "--treatment", "M0", "--seed", "11", "--check"])
    assert error.value.code == 2
    assert "Missing completed training run" in capsys.readouterr().err
