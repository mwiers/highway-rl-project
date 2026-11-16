"""Train one reward configuration, or all three sequentially, with SB3 PPO."""

import argparse
from copy import deepcopy
from importlib.metadata import version
import json
from pathlib import Path
import platform

from stable_baselines3 import PPO
from stable_baselines3.common.logger import configure
from stable_baselines3.common.monitor import Monitor
import torch

from .config import (DEFAULT_CONFIG, REWARDS, load_config, positive_int,
                     seed_value, selected_rewards, timestamp)
from .environment import make_env


def train_model(config, reward, *, seed=None, steps=None, rollout_steps=None):
    config = deepcopy(config)
    seed = config["training"]["seed"] if seed is None else seed
    steps = config["training"]["steps"] if steps is None else steps
    settings = config["training"]
    rollout_steps = settings.get("n_steps", 2048) if rollout_steps is None else rollout_steps
    gamma = settings.get("gamma", 0.99)
    ent_coef = settings.get("ent_coef", 0.0)
    settings.update(seed=seed, steps=steps, n_steps=rollout_steps, gamma=gamma, ent_coef=ent_coef)
    if rollout_steps < 2:
        raise ValueError("PPO needs at least two rollout steps")
    # Tiny MLPs run faster with one CPU thread than with many thread workers.
    torch.set_num_threads(1)
    root = Path(config["output_dir"]).resolve()
    run_id = f"{reward}_seed{seed}_{timestamp()}"
    model_path = root / "models" / f"{run_id}.zip"
    log_dir = root / "training" / run_id
    model_path.parent.mkdir(parents=True, exist_ok=True)
    log_dir.mkdir(parents=True)
    env = Monitor(make_env(config, reward), str(log_dir / "monitor.csv"))
    print(f"Training {run_id}: requested {steps} steps on CPU", flush=True)
    try:
        # These three explicit pilot settings default to SB3 values. The
        # network and all other algorithm parameters remain unchanged.
        model = PPO("MlpPolicy", env, seed=seed, device="cpu", verbose=1,
                    n_steps=rollout_steps, gamma=gamma, ent_coef=ent_coef)
        model.set_logger(configure(str(log_dir), ["stdout", "csv"]))
        model.learn(total_timesteps=steps, log_interval=1)
        model.save(model_path)
        metadata = {
            "run_id": run_id, "reward": reward, "train_seed": seed,
            "requested_steps": steps, "actual_steps": model.num_timesteps,
            "ppo": {"policy": "MlpPolicy", "device": "cpu", "torch_threads": 1,
                    "n_steps": model.n_steps, "batch_size": model.batch_size,
                    "n_epochs": model.n_epochs, "gamma": model.gamma,
                    "ent_coef": model.ent_coef},
            "config": config, "native_environment": env.unwrapped.config,
            "environment_id": env.unwrapped.spec.id,
            "versions": {name: version(name) for name in (
                "highway-env", "stable-baselines3", "gymnasium", "torch",
                "numpy", "PyYAML", "pandas", "matplotlib")},
            "python": platform.python_version(),
        }
        model_path.with_suffix(".json").write_text(
            json.dumps(metadata, indent=2) + "\n", encoding="utf-8")
    finally:
        env.close()
    print(f"Saved {model_path} ({model.num_timesteps} actual steps)", flush=True)
    return model_path


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument("--reward", choices=(*REWARDS, "all"), default="all")
    parser.add_argument("--seed", type=seed_value)
    parser.add_argument("--steps", type=positive_int)
    parser.add_argument("--output-dir", type=Path)
    parser.add_argument("--rollout-steps", type=positive_int,
                        help="override training.n_steps (default 2048; smoke test: 64)")
    args = parser.parse_args(argv)
    config = load_config(args.config)
    if args.output_dir is not None:
        config["output_dir"] = str(args.output_dir)
    for reward in selected_rewards(args.reward):
        train_model(config, reward, seed=args.seed, steps=args.steps,
                    rollout_steps=args.rollout_steps)


if __name__ == "__main__":
    main()
