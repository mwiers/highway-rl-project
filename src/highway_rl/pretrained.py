"""Import the audited public DQN's tensors into a fresh SB3 training state."""

import hashlib
import io
import json
from pathlib import Path
from zipfile import ZipFile

from stable_baselines3 import DQN
import torch


def import_dqn(checkpoint, env, *, seed=0, model_class=DQN, **overrides):
    """Never deserialize the external archive's cloudpickled Python objects.

    This importer supports the inspected 5x5 / five-action, 256x256 ReLU DQN.
    Optimizer, replay, RNG and exploration schedules start fresh for each arm.
    The imported online AND target networks retain their pretrained weights.
    """
    checkpoint = Path(checkpoint)
    with ZipFile(checkpoint) as archive:
        data = json.loads(archive.read("data"))
        if data["policy_kwargs"] != {"net_arch": [256, 256]}:
            raise ValueError("Only the audited standard 256x256 DQN is supported")
        if tuple(env.observation_space.shape) != (5, 5) or env.action_space.n != 5:
            raise ValueError("The pretrained policy requires native (5,5) observations and five actions")
        parameters = {key: data[key] for key in (
            "learning_rate", "gamma", "buffer_size", "learning_starts", "batch_size",
            "gradient_steps", "target_update_interval", "exploration_fraction",
            "exploration_initial_eps", "exploration_final_eps", "max_grad_norm")}
        if not all(type(value) in (int, float) for value in parameters.values()):
            raise ValueError("Expected plain numerical SB3 parameters")
        # Verified by static inspection of TrainFreq(1, STEP) in the archive.
        source_parameters = dict(parameters, train_freq=1)
        parameters["train_freq"] = 1
        parameters.update(overrides)
        model = model_class("MlpPolicy", env, policy_kwargs={"net_arch": [256, 256]},
                            seed=seed, device="cpu", **parameters)
        state = torch.load(io.BytesIO(archive.read("policy.pth")),
                           map_location="cpu", weights_only=True)
        model.policy.load_state_dict(state, strict=True)
        model.policy.set_training_mode(False)
        source = {
            "checkpoint": str(checkpoint.resolve()),
            "sha256": hashlib.sha256(checkpoint.read_bytes()).hexdigest(),
            "pretraining_steps": data["num_timesteps"],
            "pretraining_seed": data["seed"],
            "source_sb3_version": archive.read("_stable_baselines3_version").decode(),
            "source_hyperparameters": source_parameters,
            "import_hyperparameters": parameters,
            "optimizer_replay_and_schedule": "reset; weights only import",
            "original_environment_configuration": "not supplied by publisher; fast defaults assumed for audit",
        }
    return model, source
