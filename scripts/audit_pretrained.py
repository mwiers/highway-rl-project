"""Screen the public DQN on the current fast task without training it."""

import argparse
from copy import deepcopy
from importlib.metadata import version
import json
from pathlib import Path
import time

import numpy as np
import pandas as pd
import torch
from stable_baselines3 import PPO

from highway_env.vehicle.behavior import IDMVehicle
from highway_rl.config import load_config
from highway_rl.environment import make_env
from highway_rl.evaluate import evaluate_model, rollout_episodes
from highway_rl.pretrained import import_dqn


def probe(model, config, destination, positions=(50, 150, 500)):
    """Matched native physical scenes. Q-values are scores, not probabilities."""
    env = make_env(config)
    rows = []
    try:
        env.reset(seed=0)
        native, ego = env.unwrapped, env.unwrapped.vehicle
        for x in positions:
            for speed in (20, 25, 30):
                for scene, gap, blocked in (
                    ("clear_open", 100, False), ("free", 100, True),
                    ("lead_30", 30, True), ("lead_15", 15, True),
                    ("lead_5", 5, True), ("lead_5_open", 5, False),
                ):
                    ego.position = np.array([float(x), 4.0])
                    ego.heading, ego.speed = 0.0, float(speed)
                    ego.on_state_update()
                    ego.target_lane_index, ego.target_speed = ego.lane_index, float(speed)
                    ego.speed_index = int(np.argmin(abs(ego.target_speeds - speed)))
                    lead_speed = 25 if gap == 100 else 20
                    lead = IDMVehicle(native.road, [x + gap + ego.LENGTH, 4], 0, lead_speed)
                    native.road.vehicles = [ego, lead]
                    if blocked:
                        native.road.vehicles.extend(IDMVehicle(native.road, [x, y], 0, 25) for y in (0, 8))
                    observation = native.observation_type.observe()
                    tensor, _ = model.policy.obs_to_tensor(observation)
                    with torch.no_grad():
                        scores = model.q_net(tensor).cpu().numpy()[0]
                    rows.append(dict(ego_x_m=x, ego_speed_mps=speed, scene=scene,
                                     clearance_m=gap, leader_speed_mps=lead_speed,
                                     action=int(np.argmax(scores)),
                                     **{f"q_action{i}": float(q) for i, q in enumerate(scores)}))
    finally:
        env.close()
    pd.DataFrame(rows).to_csv(destination, index=False)


def plot_audit(root):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    summary = pd.read_csv(root / "summary.csv").set_index("model")
    names = [name for name in ("previous_ppo", "public_dqn_frozen", "always_faster") if name in summary.index]
    labels = {"previous_ppo": "Previous PPO", "public_dqn_frozen": "Pretrained DQN", "always_faster": "Always accelerate"}
    data = summary.loc[names]
    palette = {"previous_ppo": "#777777", "public_dqn_frozen": "#4C78A8", "always_faster": "#F58518"}
    colors = [palette[name] for name in names]
    fig, axes = plt.subplots(1, 3, figsize=(12, 4), layout="constrained")
    for ax, column, title, limit in zip(axes, ("mean_speed_mps", "collision_rate"),
                                        ("Mean episode speed (m/s)", "Collision rate"), (32, 1.1)):
        bars = ax.bar([labels[n] for n in names], data[column], color=colors)
        ax.bar_label(bars, labels=[f"{v:.2f}" if column == "mean_speed_mps" else f"{v:.0%}" for v in data[column]], padding=3)
        ax.set(title=title, ylim=(0, limit))
        ax.tick_params(axis="x", rotation=20)
        ax.grid(axis="y", alpha=0.2)
        ax.set_axisbelow(True)
    bottom = np.zeros(len(data))
    for action in ("left", "idle", "right", "faster", "slower"):
        values = data[f"{action}_fraction"].to_numpy()
        axes[2].bar([labels[n] for n in names], values, bottom=bottom, label=action.title())
        bottom += values
    axes[2].set(title="Deterministic action choices", ylim=(0, 1))
    axes[2].tick_params(axis="x", rotation=20)
    axes[2].legend(fontsize=8)
    audit = json.loads((root / "audit.json").read_text())
    count, start = audit["episodes"], audit["seed_start"]
    fig.suptitle(f"Baseline screening: {count} shared traffic seeds ({start}–{start + count - 1})")
    destination = root / "figures"
    destination.mkdir(exist_ok=True)
    for suffix in ("png", "pdf"):
        fig.savefig(destination / f"baseline_comparison.{suffix}", dpi=180)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--episodes", type=int, default=10)
    parser.add_argument("--seed-start", type=int, default=40000)
    parser.add_argument("--output-dir", type=Path, default=Path("experiments/04_pretrained_baseline/results"))
    parser.add_argument("--controls", action="store_true")
    parser.add_argument("--control-ppo", type=Path)
    args = parser.parse_args()
    started = time.perf_counter()
    torch.set_num_threads(1)
    config = deepcopy(load_config("experiments/04_pretrained_baseline/configs/audit.yaml"))
    config["environment"] = {"id": "highway-fast-v0"}  # native reward 0.4, no task modifications
    config["output_dir"] = str(args.output_dir)
    root = args.output_dir
    (root / "models").mkdir(parents=True, exist_ok=True)
    env = make_env(config)
    try:
        model, source = import_dqn(args.checkpoint, env)
        path = root / "models" / "public_dqn_frozen.zip"
        model.save(path)
        metadata = dict(run_id=path.stem, reward="M0", train_seed=source["pretraining_seed"],
                        algorithm="DQN", source=source, config=config,
                        native_environment=env.unwrapped.config,
                        environment_id=env.unwrapped.spec.id,
                        requested_steps=0, actual_steps=0,
                        versions={name: version(name) for name in (
                            "highway-env", "stable-baselines3", "gymnasium", "torch", "numpy")})
        path.with_suffix(".json").write_text(json.dumps(metadata, indent=2) + "\n", encoding="utf-8")
    finally:
        env.close()
    probe(model, config, root / "probes.csv")
    result = evaluate_model(path, config, episodes=args.episodes, seed_start=args.seed_start)
    print(f"Audit CSV: {result}", flush=True)
    evaluations = {"public_dqn_frozen": str(result)}
    if args.controls:
        class ConstantPolicy:
            def __init__(self, action):
                self.action = action

            def predict(self, observation, deterministic=True):
                return self.action, None

        controls = {"always_slower": ConstantPolicy(4), "always_faster": ConstantPolicy(3)}
        if args.control_ppo:
            controls["previous_ppo"] = PPO.load(args.control_ppo, device="cpu")
        for name, policy in controls.items():
            control_env = make_env(config)
            try:
                metadata = dict(run_id=name, reward="M0", train_seed=0)
                rows = rollout_episodes(policy, control_env, metadata, config["evaluation"],
                                        args.episodes, args.seed_start)
            finally:
                control_env.close()
            control_csv = root / "evaluation" / f"{name}_seeds{args.seed_start}_{args.episodes}.csv"
            pd.DataFrame(rows).to_csv(control_csv, index=False)
            evaluations[name] = str(control_csv.resolve())
    summary = []
    for name, filename in evaluations.items():
        data = pd.read_csv(filename)
        summary.append(dict(model=name, episodes=len(data), collisions=int(data.collision.sum()),
                            collision_rate=float(data.collision.mean()),
                            mean_speed_mps=float(data.mean_speed_mps.mean()),
                            low_ttc_exposure=float(data.low_ttc_exposure.mean()),
                            low_thw_exposure=float(data.low_thw_exposure.mean()),
                            mean_duration_s=float(data.duration_s.mean()),
                            lane_changes=float(data.lane_changes.mean()),
                            **{f"{action}_fraction": float(data[f"{action}_actions"].sum() / data.steps.sum())
                               for action in ("left", "idle", "right", "faster", "slower")}))
    pd.DataFrame(summary).to_csv(root / "summary.csv", index=False)
    (root / "audit.json").write_text(json.dumps(dict(
        stage="complete", source=source, episodes=args.episodes, seed_start=args.seed_start,
        config=config, evaluations=evaluations, control_ppo=str(args.control_ppo),
        elapsed_s=time.perf_counter() - started, summary=summary), indent=2) + "\n", encoding="utf-8")
    print(pd.DataFrame(summary).to_string(index=False), flush=True)
    if args.controls:
        plot_audit(root)


if __name__ == "__main__":
    main()
