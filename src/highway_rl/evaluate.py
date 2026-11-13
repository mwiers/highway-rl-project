"""One deterministic, paired-scenario evaluation pathway for all treatments."""

import argparse
import json
from pathlib import Path

from .config import ConfigError, load_config, output_root, validate_completeness, validate_run
from .environment import make_run_environment
from .metrics import collect_state, summarize_episode
from .results import (EPISODE_SCHEMA, STEP_SCHEMA, config_hash, file_hash, method_hash,
                      write_csv, write_json)


def evaluate_policy(model, config, *, treatment, training_seed, model_id,
                    checkpoint_id, timesteps, training_config_hash, split="validation",
                    env_factory=None, state_collector=None):
    """Execute only after approval. Test doubles exercise this code without physics.

    Evaluation always uses the unchanged native reward environment, independent
    of the trained policy's shaping treatment. No return is used as safety data.
    """
    validate_run(config, treatment, training_seed, purpose="evaluate", split=split)
    env_factory = env_factory or make_run_environment
    state_collector = state_collector or collect_state
    evaluation = config["evaluation"]
    scenarios = evaluation[f"{split}_scenario_seeds"]
    decision_interval = 1 / config["environment"]["config"]["policy_frequency"]
    maximum_decisions = int(config["environment"]["config"]["duration"] / decision_interval)
    env = None
    all_steps, episodes = [], []
    try:
        env = env_factory(config, "M0")
        for episode_id, scenario_seed in enumerate(scenarios):
            observation, _ = env.reset(seed=scenario_seed)
            # HighwayEnv recreates its spaces on reset.
            env.action_space.seed(scenario_seed)
            initial_lane = str(env.unwrapped.vehicle.lane_index[2])
            start_time = float(env.unwrapped.time)
            identity = {
                "model_id": model_id, "treatment": treatment, "training_seed": training_seed,
                "scenario_seed": scenario_seed, "episode_id": episode_id,
                "evaluation_split": split, "checkpoint_id": checkpoint_id,
                "timesteps": timesteps, "config_version": config["config_version"],
                "config_hash": training_config_hash, "run_kind": config["execution"]["mode"],
                "method_id": config["method_id"], "metric_version": config["metric_version"],
            }
            steps = []
            for step_index in range(1, maximum_decisions + 1):
                action, _ = model.predict(observation, deterministic=True)
                action = int(action)
                observation, native_reward, terminated, truncated, _ = env.step(action)
                state = state_collector(env, config)
                row = {**identity, **state, "step_index": step_index, "action": action,
                       "decision_interval_s": decision_interval,
                       "native_reward": float(native_reward), "ttc_penalty": 0.0, "thw_penalty": 0.0,
                       "final_reward": float(native_reward), "reward_context": "native_evaluation",
                       "terminated": bool(terminated), "truncated": bool(truncated)}
                steps.append(row)
                if terminated or truncated:
                    break
            summary = summarize_episode(
                steps, initial_lane=initial_lane, start_time_s=start_time,
                ttc_threshold_s=evaluation["ttc_threshold_s"], thw_threshold_s=evaluation["thw_threshold_s"],
            )
            all_steps.extend(steps)
            episodes.append({**identity, **summary})
    finally:
        if env is not None:
            env.close()
    return all_steps, episodes


def save_evaluation(directory, model, config, **kwargs):
    """Reserve the destination before executing, never silently repeat a split."""
    validate_run(config, kwargs["treatment"], kwargs["training_seed"], purpose="evaluate", split=kwargs.get("split", "validation"))
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=False)
    write_json(directory / "evaluation_config.json", config)
    try:
        steps, episodes = evaluate_policy(model, config, **kwargs)
        write_csv(directory / "steps.csv", steps, STEP_SCHEMA)
        write_csv(directory / "episodes.csv", episodes, EPISODE_SCHEMA)
        write_json(directory / "evaluation_manifest.json", {
            "status": "complete", "evaluation_config_hash": config_hash(config),
            "training_config_hash": kwargs["training_config_hash"],
            "method_hash": method_hash(config), "checkpoint_id": kwargs["checkpoint_id"],
            "method_id": config["method_id"], "metric_version": config["metric_version"],
            "actual_timesteps": kwargs["timesteps"], "deterministic_actions": True,
            "scenario_seeds": config["evaluation"][f"{kwargs.get('split', 'validation')}_scenario_seeds"],
        })
    except Exception as error:
        write_json(directory / "error.json", {"error_type": type(error).__name__, "error": str(error)})
        raise


def validate_model_artifacts(config, config_path, treatment, seed, *, for_final=False):
    """Read-only preflight: verify identity, budget, config snapshot and final weights."""
    root = output_root(config, config_path)
    kind = "verification" if not for_final and config["execution"]["mode"] == "verification" else "runs"
    run = root / kind / treatment / f"seed_{seed}"
    if not (run / "manifest.json").is_file():
        raise ConfigError(f"Missing completed training run for {treatment}, seed {seed}: {run}")
    manifest = json.loads((run / "manifest.json").read_text(encoding="utf-8"))
    if manifest.get("status") != "complete" or manifest.get("method_hash") != method_hash(config):
        raise ConfigError("Model run must be complete and match the frozen scientific configuration.")
    expected_kind = "verification" if kind == "verification" else "experiment"
    if (manifest.get("treatment") != treatment or manifest.get("training_seed") != seed
            or manifest.get("run_kind") != expected_kind
            or manifest.get("model_selection") != "final_step"):
        raise ConfigError("Model manifest identity, run mode or final-step selection does not match the requested policy.")
    actual = manifest.get("actual_timesteps")
    if (type(actual) is not int or actual <= 0
            or actual % config["ppo"]["hyperparameters"]["n_steps"]
            or actual != manifest.get("requested_timesteps")):
        raise ConfigError("Model manifest has an invalid or incomplete training timestep count.")
    if expected_kind == "experiment" and actual != config["training"]["total_timesteps"]:
        raise ConfigError("Final experiment policy did not complete the common full training budget.")
    if expected_kind == "verification" and actual > config["training"]["short_run_max_timesteps"]:
        raise ConfigError("Verification model exceeds the approved short-run budget.")
    snapshot_path = run / "config_snapshot.json"
    if not snapshot_path.is_file():
        raise ConfigError(f"Missing training config snapshot: {snapshot_path}")
    snapshot = json.loads(snapshot_path.read_text(encoding="utf-8"))
    if config_hash(snapshot) != manifest.get("config_hash") or method_hash(snapshot) != manifest["method_hash"]:
        raise ConfigError("Training config snapshot does not match its recorded hashes.")
    path = run / "final_model.zip"
    if not path.is_file():
        raise ConfigError(f"Missing final-step model: {path}")
    if path.stat().st_size == 0 or manifest.get("model_sha256") != file_hash(path):
        raise ConfigError("Final model weights do not match the training manifest's model_sha256.")
    return run, manifest, path


def evaluation_destination(run, split):
    """One exclusive output directory per policy/split; validation replay is separate."""
    return Path(run) / ("final" if split == "final" else "validation/replay_final")


def evaluate_run(config, config_path, treatment, seed, split, *, replay_scenario=None):
    """Load the final-step policy only; held-out final execution is separately gated."""
    validate_run(config, treatment, seed, purpose="evaluate", split=split)
    if replay_scenario is not None:
        if config["execution"].get("replay_authorized") is not True:
            raise ConfigError("Replay requires execution.replay_authorized=true after explicit permission.")
        if replay_scenario not in config["evaluation"][f"{split}_scenario_seeds"]:
            raise ConfigError("Replay scenario must belong to the selected approved split.")
    run, manifest, path = validate_model_artifacts(config, config_path, treatment, seed, for_final=split == "final")
    destination = evaluation_destination(run, split)
    if replay_scenario is None and destination.exists():
        raise FileExistsError(f"Evaluation destination already exists: {destination}")
    from stable_baselines3 import PPO
    model = PPO.load(path, device=config["ppo"]["device"])
    if int(model.num_timesteps) != manifest["actual_timesteps"]:
        raise ConfigError("Loaded model timestep count does not match its final-step training manifest.")
    if replay_scenario is not None:
        replay_policy(model, config, treatment, seed, split, replay_scenario)
        return
    save_evaluation(
        destination, model, config,
        treatment=treatment, training_seed=seed, model_id=manifest["model_id"],
        checkpoint_id="final", timesteps=manifest["actual_timesteps"],
        training_config_hash=manifest["config_hash"], split=split,
    )


def replay_policy(model, config, treatment, seed, split, scenario_seed):
    """Minimal authorized human replay in native HighwayEnv; no recording or data export."""
    validate_run(config, treatment, seed, purpose="evaluate", split=split)
    if config["execution"].get("replay_authorized") is not True:
        raise ConfigError("Replay requires execution.replay_authorized=true.")
    if scenario_seed not in config["evaluation"][f"{split}_scenario_seeds"]:
        raise ConfigError("Replay scenario must belong to its approved split.")
    env = None
    try:
        env = make_run_environment(config, "M0", render_mode="human")
        observation, _ = env.reset(seed=scenario_seed)
        env.action_space.seed(scenario_seed)
        maximum = int(config["environment"]["config"]["duration"] * config["environment"]["config"]["policy_frequency"])
        for _ in range(maximum):
            action, _ = model.predict(observation, deterministic=True)
            observation, _, terminated, truncated, _ = env.step(int(action))
            if terminated or truncated:
                return
        raise RuntimeError("Replay exceeded the native episode duration without an ending flag.")
    finally:
        if env is not None:
            env.close()


def main(argv=None):
    parser = argparse.ArgumentParser(description="Evaluate paired scenarios; requires explicit execution approval.")
    parser.add_argument("--config", required=True)
    parser.add_argument("--split", choices=("validation", "final"), required=True)
    selection = parser.add_mutually_exclusive_group(required=True)
    selection.add_argument("--all", action="store_true")
    selection.add_argument("--treatment", choices=("M0", "M1", "M2"))
    parser.add_argument("--seed", type=int)
    parser.add_argument("--replay", action="store_true", help="Separately authorized human replay; exports no data/video.")
    parser.add_argument("--scenario-seed", type=int, help="One approved scenario for --replay.")
    parser.add_argument("--check", action="store_true", help="Read-only config/model/destination preflight; never load policies or simulate.")
    args = parser.parse_args(argv)
    try:
        config = load_config(args.config)
        from .config import require_authorized
        if not args.check:
            require_authorized(config)
        if not args.all and args.seed is None:
            raise ConfigError("--seed is required with --treatment.")
        if args.all and args.seed is not None:
            raise ConfigError("--all cannot be combined with --seed.")
        if args.replay and (args.all or args.scenario_seed is None):
            raise ConfigError("--replay requires one treatment, training seed and --scenario-seed; --all is forbidden.")
        if not args.replay and args.scenario_seed is not None:
            raise ConfigError("--scenario-seed is only accepted with --replay.")
        if args.check and args.replay:
            raise ConfigError("--check is an artifact check; use it without --replay.")
        treatments = ("M0", "M1", "M2") if args.all else (args.treatment,)
        seeds = config["training"]["training_seeds"] if args.all else [args.seed]
        if not seeds:
            raise ConfigError("training.training_seeds is pending.")
        if args.check:
            problems = []
            for treatment in treatments:
                validate_completeness(config, treatment)
                for seed in seeds:
                    if seed not in config["training"]["training_seeds"]:
                        raise ConfigError("Selected seed is outside training.training_seeds.")
                    try:
                        run, _, _ = validate_model_artifacts(config, args.config, treatment, seed, for_final=args.split == "final")
                        destination = evaluation_destination(run, args.split)
                        if destination.exists():
                            raise FileExistsError(f"Evaluation destination already exists: {destination}")
                    except (ValueError, OSError, KeyError) as error:
                        problems.append(f"{treatment}, seed {seed}: {error}")
            if problems:
                parser.exit(2, "Read-only evaluation preflight failed:\n" + "\n".join(problems) + "\n")
            print(f"Read-only preflight passed for {len(treatments) * len(seeds)} policies; no model was loaded and execution authorization is unchanged.")
            return
        # Preflight the entire matrix before loading even the first model.
        for treatment in treatments:
            for seed in seeds:
                validate_run(config, treatment, seed, purpose="evaluate", split=args.split)
        # Check the complete artifact matrix before loading any policy or using a scenario.
        for treatment in treatments:
            for seed in seeds:
                run, _, _ = validate_model_artifacts(config, args.config, treatment, seed, for_final=args.split == "final")
                destination = evaluation_destination(run, args.split)
                if not args.replay and destination.exists():
                    raise FileExistsError(f"Evaluation destination already exists: {destination}")
        for treatment in treatments:
            for seed in seeds:
                evaluate_run(config, args.config, treatment, seed, args.split,
                             replay_scenario=args.scenario_seed if args.replay else None)
    except (ValueError, NotImplementedError, OSError, KeyError) as error:
        parser.exit(2, f"error: {error}\n")


if __name__ == "__main__":
    main()
