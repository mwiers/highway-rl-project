"""Fine-tune independent M0/M1/M2 copies of the audited public DQN."""

import argparse
from copy import deepcopy
import hashlib
from importlib.metadata import version
import json
from pathlib import Path
import time

from stable_baselines3.common.logger import configure
from stable_baselines3.common.monitor import Monitor
from stable_baselines3 import DQN
import torch

from .config import REWARDS, load_config, positive_int, seed_value, selected_rewards, timestamp
from .environment import make_env
from .pretrained import import_dqn


class CheckpointDQN(DQN):
    """Record completed SB3 updates; all learning is delegated to SB3 DQN.

    SB3's rollout callbacks run BEFORE the gradient update for that step. This
    observation hook saves a checkpoint AFTER DQN.train updates its optimizer
    and update counter. The saved ZIP loads with the ordinary SB3 DQN class.
    """

    def train(self, *args, **kwargs):
        super().train(*args, **kwargs)
        if getattr(self, "_after_update", None) is not None:
            self._after_update(self)

    def _excluded_save_params(self):
        return super()._excluded_save_params() + ["_after_update"]


def write_json(path, value):
    """Atomically publish a small local status or metadata file."""
    path = Path(path)
    temporary = path.with_name(path.name + ".tmp")
    temporary.write_text(json.dumps(value, indent=2) + "\n", encoding="utf-8")
    temporary.replace(path)


def policy_digest(model):
    digest = hashlib.sha256()
    for key, tensor in sorted(model.policy.state_dict().items()):
        digest.update(key.encode())
        digest.update(tensor.detach().cpu().numpy().tobytes())
    return digest.hexdigest()


def fine_tune_model(config, reward, *, seed=None, steps=None):
    config = deepcopy(config)
    seed = config["training"]["seed"] if seed is None else seed
    steps = config["training"]["steps"] if steps is None else steps
    config["training"].update(seed=seed, steps=steps)
    settings = config["pretrained"]
    checkpoint = Path(settings["checkpoint"])
    if hashlib.sha256(checkpoint.read_bytes()).hexdigest() != settings["sha256"]:
        raise ValueError("The pretrained source does not match the pinned checkpoint SHA256")
    if config["environment"] != {"id": "highway-fast-v0", "high_speed_reward": 0.4}:
        raise ValueError("This validated baseline uses highway-fast-v0 and the native 0.4 speed reward")
    parameters = {key: settings[key] for key in (
        "learning_rate", "learning_starts", "exploration_initial_eps",
        "exploration_final_eps", "exploration_fraction")}
    if not 0 < parameters["learning_rate"] < 1:
        raise ValueError("Use a learning rate between zero and one")
    if type(parameters["learning_starts"]) is not int or parameters["learning_starts"] < 0:
        raise ValueError("learning_starts must be a nonnegative integer")
    if not (0 <= parameters["exploration_final_eps"] <= parameters["exploration_initial_eps"] <= 1
            and 0 < parameters["exploration_fraction"] <= 1):
        raise ValueError("Check the exploration probabilities and fraction")
    checkpoints = config["training"].get("checkpoint_steps", [])
    if (any(type(n) is not int or not parameters["learning_starts"] < n <= steps for n in checkpoints)
            or checkpoints != sorted(set(checkpoints))):
        raise ValueError("Checkpoint steps must be increasing integers after replay warmup and within the budget")
    torch.set_num_threads(1)
    root = Path(config["output_dir"]).resolve()
    run_id = f"{reward}_seed{seed}_{timestamp()}"
    model_path = root / "models" / f"{run_id}.zip"
    log_dir = root / "training" / run_id
    model_path.parent.mkdir(parents=True, exist_ok=True)
    log_dir.mkdir(parents=True)
    env = Monitor(make_env(config, reward), str(log_dir / "monitor.csv"))
    started = time.perf_counter()
    checkpoint_paths = {}
    progress_interval = config["training"].get("progress_interval_steps", 1000)
    if type(progress_interval) is not int or progress_interval <= 0:
        raise ValueError("progress_interval_steps must be a positive integer")
    try:
        model, source = import_dqn(checkpoint, env, seed=seed,
                                   model_class=CheckpointDQN if checkpoints else DQN,
                                   **parameters)
        initial_digest = policy_digest(model)
        initial_replay_size = model.replay_buffer.size()
        initial_optimizer_states = len(model.policy.optimizer.state)
        versions = {name: version(name) for name in (
            "highway-env", "stable-baselines3", "gymnasium", "torch", "numpy")}

        def snapshot(path, *, final=False, replay_path=None):
            model.save(path)
            metadata = dict(
                run_id=run_id if final else f"{run_id}_step{model.num_timesteps:06d}",
                training_run_id=run_id, training_log_dir=str(log_dir),
                reward=reward, algorithm="DQN", train_seed=seed,
                requested_steps=steps, actual_steps=model.num_timesteps,
                gradient_updates=model._n_updates, checkpoint_steps=list(checkpoints),
                dqn=dict(policy="MlpPolicy", net_arch=[256, 256], device="cpu", torch_threads=1,
                         **source["import_hyperparameters"]),
                source=source, initial_policy_sha256=initial_digest,
                final_policy_sha256=policy_digest(model),
                initial_replay_size=initial_replay_size, initial_optimizer_states=initial_optimizer_states,
                replay_size=model.replay_buffer.size(), config=config,
                model_sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
                native_environment=env.unwrapped.config, environment_id=env.unwrapped.spec.id,
                elapsed_s=time.perf_counter() - started, versions=versions,
                checkpoint_capture="after the complete SB3 gradient update",
                intermediate_checkpoints=dict(checkpoint_paths))
            if replay_path is not None:
                metadata.update(replay_buffer=str(replay_path),
                                replay_buffer_sha256=hashlib.sha256(replay_path.read_bytes()).hexdigest())
            write_json(path.with_suffix(".json"), metadata)

        def status(stage):
            write_json(log_dir / "status.json", dict(
                stage=stage, run_id=run_id, reward=reward, train_seed=seed,
                steps=model.num_timesteps, planned_steps=steps,
                gradient_updates=model._n_updates, elapsed_s=time.perf_counter() - started,
                updated_utc=timestamp(), checkpoints=dict(checkpoint_paths)))

        def after_update(_):
            if model.num_timesteps in checkpoints and model.num_timesteps != steps:
                destination = root / "models" / "checkpoints" / run_id
                destination.mkdir(parents=True, exist_ok=True)
                path = destination / f"{run_id}_step{model.num_timesteps:06d}.zip"
                checkpoint_paths[str(model.num_timesteps)] = str(path)
                snapshot(path)
                print(f"Saved checkpoint {reward}/seed{seed}: {model.num_timesteps} steps, "
                      f"{model._n_updates} updates", flush=True)
            if model.num_timesteps % progress_interval == 0:
                status("training")

        if checkpoints:
            model._after_update = after_update
        model.set_logger(configure(str(log_dir), ["stdout", "csv"]))
        status("training")
        print(f"Fine-tuning {run_id}: {steps} additional steps, fresh replay and optimizer", flush=True)
        model.learn(total_timesteps=steps, log_interval=10)
        replay_path = None
        if config["training"].get("save_replay_buffer", False):
            replay_path = root / "replay_buffers" / f"{run_id}.pkl"
            replay_path.parent.mkdir(exist_ok=True)
            model.save_replay_buffer(replay_path)
        checkpoint_paths[str(model.num_timesteps)] = str(model_path)
        snapshot(model_path, final=True, replay_path=replay_path)
        status("complete")
    except BaseException:
        if "model" in locals() and "status" in locals():
            status("interrupted")
        raise
    finally:
        if "model" in locals():
            if getattr(model, "_logger", None) is not None:
                model.logger.close()
            if isinstance(model, CheckpointDQN):
                model._after_update = None
        env.close()
    print(f"Saved {model_path}; {model._n_updates} gradient updates", flush=True)
    return model_path


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=Path("experiments/05_pretrained_finetuning_5k/configs/pretrained.yaml"))
    parser.add_argument("--reward", choices=(*REWARDS, "all"), default="all")
    parser.add_argument("--seed", type=seed_value)
    parser.add_argument("--steps", type=positive_int)
    parser.add_argument("--output-dir", type=Path)
    args = parser.parse_args(argv)
    config = load_config(args.config)
    if args.output_dir:
        config["output_dir"] = str(args.output_dir)
    for reward in selected_rewards(args.reward):
        fine_tune_model(config, reward, seed=args.seed, steps=args.steps)


if __name__ == "__main__":
    main()
