"""Seeded PPO orchestration; execution is disabled in the supplied config."""

import argparse
from copy import deepcopy
from pathlib import Path
import random
import time

import gymnasium as gym
import numpy as np
import torch
from stable_baselines3 import PPO
from stable_baselines3.common.callbacks import BaseCallback, CallbackList, CheckpointCallback
from stable_baselines3.common.logger import configure
from stable_baselines3.common.monitor import Monitor

from .config import ConfigError, load_config, output_root, ppo_kwargs, require_authorized, validate_run
from .environment import make_run_environment
from .evaluate import save_evaluation
from .results import config_hash, file_hash, method_hash, provenance, reserve_run, update_manifest, write_json


class SeededTrainingEnvironment(gym.Wrapper):
    """Seed the first policy reset and each recreated action sampler.

    After the first reset, simulator RNG continues its seeded stream. Action
    sampler seeds derive deterministically from (training seed, reset index).
    """

    def __init__(self, env, seed, model_id, treatment):
        super().__init__(env)
        self.training_seed = seed
        self.model_id = model_id
        self.treatment = treatment
        self.reset_index = 0

    def reset(self, *, seed=None, options=None):
        if self.reset_index == 0 and seed is None:
            seed = self.training_seed
        result = self.env.reset(seed=seed, options=options)
        action_seed = int(np.random.SeedSequence([self.training_seed, self.reset_index]).generate_state(1)[0])
        self.env.action_space.seed(action_seed)
        self.reset_index += 1
        return result

    def step(self, action):
        obs, reward, terminated, truncated, info = self.env.step(action)
        info = {**info, "model_id": self.model_id, "treatment": self.treatment, "training_seed": self.training_seed}
        components = info.get("reward_components", {"native_reward": float(reward), "ttc_penalty": 0.0,
                                                     "thw_penalty": 0.0, "final_reward": float(reward)})
        info.update({key: components[key] for key in ("native_reward", "ttc_penalty", "thw_penalty", "final_reward")})
        return obs, reward, terminated, truncated, info


class ValidationCallback(BaseCallback):
    """Schedule common validation by real env timesteps, with n_envs fixed at 1."""

    def __init__(self, config, run, treatment, seed, model_id, budget):
        super().__init__()
        self.experiment = config
        self.run = Path(run)
        self.treatment = treatment
        self.seed = seed
        self.model_id = model_id
        self.budget = budget

    def _on_step(self):
        self.logger.record("run/treatment", self.treatment)
        self.logger.record("run/training_seed", self.seed)
        self.logger.record("run/model_id", self.model_id)
        frequency = self.experiment["evaluation"]["eval_frequency"]
        # Final validation occurs after the last PPO update, outside this callback.
        if self.num_timesteps % frequency == 0 and self.num_timesteps < self.budget:
            save_evaluation(
                self.run / "validation" / f"step_{self.num_timesteps}", self.model, self.experiment,
                treatment=self.treatment, training_seed=self.seed, model_id=self.model_id,
                checkpoint_id=f"step_{self.num_timesteps}", timesteps=self.num_timesteps,
                training_config_hash=config_hash(self.experiment), split="validation",
            )
        return True


def train_run(config, config_path, treatment, seed, *, timesteps=None):
    """Validate first, reserve a unique run, train/save, then validate final weights.

    Never executed with real environments in Steps 2/3. Unit tests replace PPO,
    environments, logging and validation with explicitly synthetic test doubles.
    """
    budget = validate_run(config, treatment, seed, purpose="train", timesteps=timesteps)
    run, model_id = reserve_run(output_root(config, config_path), config, treatment, seed)
    manifest = {**provenance(config, Path(config_path).resolve().parent.parent),
                "model_id": model_id, "treatment": treatment, "training_seed": seed,
                "method_hash": method_hash(config), "run_kind": config["execution"]["mode"],
                "method_id": config["method_id"], "metric_version": config["metric_version"],
                "source_specification": config["source_specification"], "references": deepcopy(config["references"]),
                "status": "running", "requested_timesteps": budget, "actual_timesteps": 0,
                "short_run_override": timesteps, "model_selection": "final_step",
                "ppo": deepcopy(config["ppo"]), "reward": deepcopy(config["reward"]),
                "environment": deepcopy(config["environment"]),
                "scenario_seeds": deepcopy(config["evaluation"]),
                "seed_provenance": "Python/NumPy/torch/PPO=training_seed; first simulator reset=training_seed; action sampler=SeedSequence(training_seed, reset_index)",
                "checkpoints": []}
    write_json(run / "config_snapshot.json", config)
    write_json(run / "manifest.json", manifest)
    env = model = logger = None
    start = time.perf_counter()
    try:
        random.seed(seed)
        np.random.seed(seed)
        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)
        env = make_run_environment(config, treatment)
        env = SeededTrainingEnvironment(env, seed, model_id, treatment)
        env = Monitor(env, str(run / "training.monitor.csv"),
                      info_keywords=("model_id", "treatment", "training_seed", "native_reward", "ttc_penalty", "thw_penalty", "final_reward"), override_existing=False)
        model = PPO("MlpPolicy", env, seed=seed, device=config["ppo"]["device"], **ppo_kwargs(config))
        logger = configure(str(run / "sb3"), ["csv"])
        model.set_logger(logger)
        callbacks = [ValidationCallback(config, run, treatment, seed, model_id, budget)]
        frequency = config["training"]["checkpoint_frequency"]
        if frequency:
            callbacks.append(CheckpointCallback(save_freq=frequency, save_path=str(run / "checkpoints"), name_prefix=model_id))
        model.learn(total_timesteps=budget, callback=CallbackList(callbacks), progress_bar=False)
        actual = int(model.num_timesteps)
        manifest["actual_timesteps"] = actual
        if actual != budget:
            raise RuntimeError(f"Actual PPO timesteps {actual} differ from approved budget {budget}.")
        model.save(run / "final_model.zip")
        if not (run / "final_model.zip").is_file():
            raise RuntimeError("PPO.save did not produce final_model.zip.")
        manifest["model_sha256"] = file_hash(run / "final_model.zip")
        save_evaluation(
            run / "validation" / "final", model, config, treatment=treatment, training_seed=seed,
            model_id=model_id, checkpoint_id="final", timesteps=actual,
            training_config_hash=config_hash(config), split="validation",
        )
        manifest.update({"status": "complete", "resolved_device": str(model.device),
                         "policy_architecture": str(model.policy),
                         "checkpoints": [str(p.relative_to(run)) for p in sorted((run / "checkpoints").glob("*.zip"))]})
    except Exception as error:
        manifest.update({"status": "failed", "error_type": type(error).__name__, "error": str(error),
                         "actual_timesteps": int(getattr(model, "num_timesteps", 0))})
        raise
    finally:
        manifest["elapsed_seconds"] = time.perf_counter() - start
        try:
            if env is not None:
                env.close()
        finally:
            if logger is not None:
                logger.close()
            update_manifest(run / "manifest.json", manifest)
    return run


def main(argv=None):
    parser = argparse.ArgumentParser(description="Train PPO only after explicit configuration/execution approval.")
    parser.add_argument("--config", required=True)
    selection = parser.add_mutually_exclusive_group(required=True)
    selection.add_argument("--all", action="store_true")
    selection.add_argument("--treatment", choices=("M0", "M1", "M2"))
    parser.add_argument("--seed", type=int)
    parser.add_argument("--timesteps", type=int, help="Approved SHORT-RUN override, only in verification mode.")
    args = parser.parse_args(argv)
    try:
        config = load_config(args.config)
        require_authorized(config)
        if not args.all and args.seed is None:
            raise ConfigError("--seed is required with --treatment.")
        if args.all and (args.seed is not None or args.timesteps is not None):
            raise ConfigError("--all forbids --seed/--timesteps; short-run verification must name one treatment/seed.")
        treatments = ("M0", "M1", "M2") if args.all else (args.treatment,)
        seeds = config["training"]["training_seeds"] if args.all else [args.seed]
        if not seeds:
            raise ConfigError("training.training_seeds is pending.")
        for treatment in treatments:
            for seed in seeds:
                validate_run(config, treatment, seed, purpose="train", timesteps=args.timesteps)
        for treatment in treatments:
            for seed in seeds:
                train_run(config, args.config, treatment, seed, timesteps=args.timesteps)
    except (ValueError, NotImplementedError, OSError, KeyError) as error:
        parser.exit(2, f"error: {error}\n")


if __name__ == "__main__":
    main()
