"""Verify tensor-only import preserves predictions and resets training state."""

import numpy as np
from stable_baselines3 import DQN
import torch

from highway_rl.config import load_config
from highway_rl.environment import make_env
from highway_rl.pretrained import import_dqn
from highway_rl.fine_tune import CheckpointDQN


def test_checkpoint_hook_preserves_learning_and_saves_complete_updates(tmp_path):
    torch.set_num_threads(1)
    config = load_config()
    config["environment"] = {"id": "highway-fast-v0", "vehicles_count": 0}
    environments = [make_env(config) for _ in range(2)]
    parameters = dict(policy_kwargs={"net_arch": [256, 256]}, buffer_size=256,
                      learning_starts=16, batch_size=32, train_freq=1,
                      target_update_interval=64, seed=17, device="cpu")
    try:
        standard = DQN("MlpPolicy", environments[0], **parameters)
        standard.learn(total_timesteps=128)
        recorded = CheckpointDQN("MlpPolicy", environments[1], **parameters)
        snapshots = []

        def save_after_update(model):
            if model.num_timesteps in (32, 96, 128):
                path = tmp_path / f"step{model.num_timesteps}.zip"
                model.save(path)
                snapshots.append((path, model.num_timesteps, model._n_updates))

        recorded._after_update = save_after_update
        recorded.learn(total_timesteps=128)
        assert recorded._n_updates == standard._n_updates == 112
        for key, tensor in standard.policy.state_dict().items():
            assert torch.equal(tensor, recorded.policy.state_dict()[key])
        assert [(step, updates) for _, step, updates in snapshots] == [(32, 16), (96, 80), (128, 112)]
        from zipfile import ZipFile
        import json
        for path, step, updates in snapshots:
            reloaded = DQN.load(path, device="cpu")
            assert reloaded.num_timesteps == step and reloaded._n_updates == updates
            with ZipFile(path) as archive:
                assert "_after_update" not in json.loads(archive.read("data"))
    finally:
        for env in environments:
            env.close()


def test_import_preserves_predictions_and_resets_training_state(tmp_path):
    torch.set_num_threads(1)
    config = load_config()
    config["environment"] = {"id": "highway-fast-v0"}
    env0, env2 = make_env(config, "M0"), make_env(config, "M2")
    try:
        original = DQN("MlpPolicy", env0, policy_kwargs={"net_arch": [256, 256]},
                       buffer_size=128, learning_starts=0, train_freq=1, seed=7)
        original.learn(total_timesteps=16)
        checkpoint = tmp_path / "source.zip"
        original.save(checkpoint)
        a, source = import_dqn(checkpoint, env0, seed=0)
        b, _ = import_dqn(checkpoint, env2, seed=1)
        assert source["pretraining_steps"] == 16
        assert a.num_timesteps == b.num_timesteps == 0
        assert a.replay_buffer.size() == b.replay_buffer.size() == 0
        assert len(a.policy.optimizer.state) == len(b.policy.optimizer.state) == 0
        for key, value in original.policy.state_dict().items():
            assert torch.equal(value, a.policy.state_dict()[key])
            assert torch.equal(value, b.policy.state_dict()[key])
        observation, _ = env0.reset(seed=123)
        assert int(original.predict(observation, deterministic=True)[0]) == int(a.predict(observation, deterministic=True)[0])
        reload_path = tmp_path / "converted.zip"
        a.save(reload_path)
        reloaded = DQN.load(reload_path, device="cpu")
        tensor, _ = a.policy.obs_to_tensor(observation)
        with torch.no_grad():
            np.testing.assert_array_equal(a.q_net(tensor).numpy(), reloaded.q_net(tensor).numpy())
    finally:
        env0.close()
        env2.close()
