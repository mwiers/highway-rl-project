"""Evaluate saved policies with deterministic actions and shared traffic seeds."""

import argparse
import csv
import json
from pathlib import Path

import numpy as np
from stable_baselines3 import DQN, PPO
import torch

from .config import (DEFAULT_CONFIG, REWARDS, load_config, positive_int,
                     seed_value, selected_rewards, timestamp)
from .environment import make_env


def latest_models(root, rewards, seed):
    paths = []
    for reward in rewards:
        candidates = sorted((Path(root) / "models").glob(f"{reward}_seed{seed}_*.zip"))
        if not candidates:
            raise FileNotFoundError(f"No saved {reward} model with training seed {seed}")
        paths.append(candidates[-1])
    return paths


def rollout_episodes(model, env, metadata, thresholds, episodes, seed_start):
    """Use identical measurements for saved agents and diagnostic controllers."""
    rows = []
    print(f"Evaluating {metadata['run_id']}: {episodes} episodes", flush=True)
    for episode in range(episodes):
        eval_seed = seed_start + episode
        observation, _ = env.reset(seed=eval_seed)
        native = env.unwrapped
        previous_lane = native.vehicle.lane_index
        start_time = native.time
        speeds, ttcs, thws = [], [], []
        action_counts = [0] * env.action_space.n
        collision, lane_changes = False, 0
        done = False
        while not done:
            action, _ = model.predict(observation, deterministic=True)
            action_counts[int(action)] += 1
            observation, _, terminated, truncated, info = env.step(int(action))
            done = terminated or truncated
            speeds.append(float(abs(native.vehicle.speed)))
            if info["ttc_s"] is not None:
                ttcs.append(info["ttc_s"])
            if info["thw_s"] is not None:
                thws.append(info["thw_s"])
            collision |= bool(native.vehicle.crashed)
            lane = native.vehicle.lane_index
            lane_changes += int(lane != previous_lane)
            previous_lane = lane
        rows.append({
            "reward": metadata["reward"], "train_seed": metadata["train_seed"],
            "model_id": metadata["run_id"], "episode": episode + 1,
            "eval_seed": eval_seed, "collision": int(collision),
            "mean_speed_mps": float(np.mean(speeds)),
            "min_ttc_s": min(ttcs, default=None),
            "min_thw_s": min(thws, default=None),
            "low_ttc_exposure": (sum(t < thresholds["ttc_threshold_s"] for t in ttcs)
                                 / len(ttcs) if ttcs else None),
            "low_thw_exposure": (sum(t < thresholds["thw_threshold_s"] for t in thws)
                                 / len(thws) if thws else None),
            "duration_s": float(native.time - start_time),
            "lane_changes": lane_changes, "steps": len(speeds),
            "ttc_applicable_states": len(ttcs), "thw_applicable_states": len(thws),
            "left_actions": action_counts[0], "idle_actions": action_counts[1],
            "right_actions": action_counts[2], "faster_actions": action_counts[3],
            "slower_actions": action_counts[4],
        })
        print(f"  Episode {episode + 1}/{episodes}, seed {eval_seed}: "
              f"collision={int(collision)}, speed={np.mean(speeds):.2f} m/s", flush=True)
    return rows


def evaluate_model(model_path, config, *, episodes=None, seed_start=None):
    """One CSV row per episode; unavailable times/exposures are empty cells."""
    model_path = Path(model_path).resolve()
    metadata_path = model_path.with_suffix(".json")
    if not metadata_path.is_file():
        raise FileNotFoundError(f"Keep the model's training configuration alongside it: {metadata_path}")
    metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
    episodes = config["evaluation"]["episodes"] if episodes is None else episodes
    seed_start = config["evaluation"]["seed_start"] if seed_start is None else seed_start
    if episodes <= 0 or not 0 <= seed_start <= seed_start + episodes - 1 < 2**32:
        raise ValueError("Episodes must be positive and all evaluation seeds must fit uint32")
    thresholds = config["evaluation"]
    torch.set_num_threads(1)
    algorithm = {"PPO": PPO, "DQN": DQN}[metadata.get("algorithm", "PPO")]
    model = algorithm.load(model_path, device="cpu")
    # Restore the reward parameters used for training. Evaluation thresholds
    # come from the current config and are common to every compared model.
    env = make_env(metadata["config"], metadata["reward"])
    try:
        rows = rollout_episodes(model, env, metadata, thresholds, episodes, seed_start)
    finally:
        env.close()
    destination = Path(config["output_dir"]).resolve() / "evaluation"
    destination.mkdir(parents=True, exist_ok=True)
    csv_path = destination / f"{metadata['run_id']}_eval_{timestamp()}.csv"
    with csv_path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    means = {key: float(np.mean([r[key] for r in rows if r[key] is not None]))
             if any(r[key] is not None for r in rows) else None
             for key in ("collision", "mean_speed_mps", "min_ttc_s", "min_thw_s",
                         "low_ttc_exposure", "low_thw_exposure", "duration_s", "lane_changes")}
    means["collision_rate"] = means.pop("collision")
    csv_path.with_suffix(".json").write_text(json.dumps({
        "model": str(model_path), "training": metadata,
        "episodes": episodes, "seed_start": seed_start,
        "evaluation": dict(thresholds, episodes=episodes, seed_start=seed_start),
        "summary": means,
    }, indent=2) + "\n", encoding="utf-8")
    print(f"Collision rate: {means['collision_rate']:.1%}; "
          f"mean speed: {means['mean_speed_mps']:.2f} m/s\nSaved {csv_path}", flush=True)
    return csv_path


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    selection = parser.add_mutually_exclusive_group()
    selection.add_argument("--model", type=Path, help="a saved model ZIP with its JSON configuration")
    selection.add_argument("--reward", choices=(*REWARDS, "all"), default="all",
                           help="select latest model(s) for the training seed")
    parser.add_argument("--seed", type=seed_value, help="training seed used to select model(s)")
    parser.add_argument("--episodes", type=positive_int)
    parser.add_argument("--seed-start", type=seed_value)
    parser.add_argument("--output-dir", type=Path)
    args = parser.parse_args(argv)
    config = load_config(args.config)
    if args.output_dir is not None:
        config["output_dir"] = str(args.output_dir)
    seed = config["training"]["seed"] if args.seed is None else args.seed
    models = ([args.model] if args.model else latest_models(
        config["output_dir"], selected_rewards(args.reward), seed))
    for model in models:
        evaluate_model(model, config, episodes=args.episodes, seed_start=args.seed_start)


if __name__ == "__main__":
    main()
