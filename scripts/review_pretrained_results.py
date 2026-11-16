"""Evaluate and review the completed, equal-budget pretrained reward pilot."""

import argparse
import hashlib
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from stable_baselines3 import DQN
import torch
from highway_env.vehicle.behavior import IDMVehicle

from audit_pretrained import probe
from highway_rl.config import REWARDS, load_config, seed_value, timestamp
from highway_rl.evaluate import evaluate_model, latest_models
from highway_rl.environment import make_env
from highway_rl.fine_tune import policy_digest
from highway_rl.plots import compare_results


def check_close_leaders(models, config, *, forced_action=None):
    """One-second synthetic stress checks, separate from random-traffic results."""
    rows = []
    for label, path in models.items():
        model = DQN.load(path, device="cpu") if forced_action is None else None
        env = make_env(config, "M0" if label == "Frozen" else label)
        try:
            for x in (150, 500):
                env.reset(seed=0)
                native, ego = env.unwrapped, env.unwrapped.vehicle
                ego.position = np.array([float(x), 4.0])
                ego.heading, ego.speed = 0.0, 25.0
                ego.on_state_update()
                ego.target_lane_index, ego.target_speed = ego.lane_index, 25.0
                ego.speed_index = int(np.argmin(abs(ego.target_speeds - 25)))
                neighbors = [IDMVehicle(native.road, [x + 10, 4], 0, 20),
                             *[IDMVehicle(native.road, [x, y], 0, 25) for y in (0, 8)]]
                for car in neighbors:
                    car.check_collisions = False  # Preserve fast-task NPC collision setting.
                native.road.vehicles = [ego, *neighbors]
                observation = native.observation_type.observe()
                action = int(model.predict(observation, deterministic=True)[0]) if forced_action is None else forced_action
                _, reward, _, _, info = env.step(action)
                row = dict(model=label, ego_x_m=x, initial_ego_speed_mps=25,
                                 initial_clearance_m=5, leader_speed_mps=20,
                                 both_adjacent_lanes_occupied=True, action=action,
                                 collision_after_one_second=bool(ego.crashed),
                                 speed_after_mps=float(ego.speed),
                                 ttc_after_s=info["ttc_s"], thw_after_s=info["thw_s"])
                if forced_action is not None:
                    row.update(reward_after_one_second=float(reward),
                               native_reward_after_one_second=info["baseline_reward"])
                rows.append(row)
        finally:
            env.close()
    return pd.DataFrame(rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=seed_value, default=0)
    args = parser.parse_args()
    torch.set_num_threads(1)
    config = load_config("experiments/05_pretrained_finetuning_5k/configs/pretrained.yaml")
    model_root = Path(config["output_dir"])
    original_study = json.loads((model_root / "study.json").read_text())
    root = model_root if args.seed == 0 else model_root / "repeats" / f"seed{args.seed}"
    root.mkdir(parents=True, exist_ok=True)
    config["output_dir"], config["training"]["seed"] = str(root), args.seed
    paths = latest_models(model_root, REWARDS, args.seed)
    metadata = [json.loads(path.with_suffix(".json").read_text()) for path in paths]
    assert all(m["actual_steps"] == m["requested_steps"] == config["training"]["steps"] for m in metadata)
    assert all(m["initial_replay_size"] == m["initial_optimizer_states"] == 0 for m in metadata)
    assert all(m["gradient_updates"] == config["training"]["steps"] - config["pretrained"]["learning_starts"] for m in metadata)
    assert len({m["initial_policy_sha256"] for m in metadata}) == 1
    assert len({m["final_policy_sha256"] for m in metadata}) == len(REWARDS)
    assert all(m["final_policy_sha256"] != m["initial_policy_sha256"] for m in metadata)
    assert all(m["source"]["sha256"] == config["pretrained"]["sha256"] for m in metadata)
    study = (original_study if args.seed == 0 else dict(
        started_utc=timestamp(), config=config, fine_tuning_seed=args.seed,
        frozen_reference=original_study["frozen_reference"],
        frozen_evaluation_reused=original_study["evaluations"]["Frozen"]))
    study.update(stage="evaluation", models={r: str(p.resolve()) for r, p in zip(REWARDS, paths)})
    (root / "study.json").write_text(json.dumps(study, indent=2) + "\n")
    models = {"Frozen": Path(study["frozen_reference"]), **dict(zip(REWARDS, paths))}
    evaluations, frames, summary, checks = {}, {}, [], {}
    (root / "probes").mkdir(exist_ok=True)
    for label, path in models.items():
        csv_path = (Path(study["frozen_evaluation_reused"])
                    if label == "Frozen" and "frozen_evaluation_reused" in study
                    else evaluate_model(path, config))
        evaluations[label] = str(csv_path.resolve())
        data = pd.read_csv(csv_path)
        frames[label] = data.set_index("eval_seed")
        model = DQN.load(path, device="cpu")
        if label == "Frozen":
            assert policy_digest(model) == metadata[0]["initial_policy_sha256"]
        probe_path = root / "probes" / f"{label}.csv"
        probe(model, config, probe_path)
        probes = pd.read_csv(probe_path)
        responses = []
        for x in (150, 500):
            for speed in (25, 30):
                scene = probes[(probes.ego_x_m == x) & (probes.ego_speed_mps == speed)].set_index("scene")
                responses.append(bool(scene.loc["free", "action"] != 4 and scene.loc["lead_5", "action"] == 4))
        row = dict(model=label, episodes=len(data), collisions=int(data.collision.sum()),
                   collision_rate=float(data.collision.mean()),
                   mean_speed_mps=float(data.mean_speed_mps.mean()),
                   mean_min_ttc_s=float(data.min_ttc_s.mean()), mean_min_thw_s=float(data.min_thw_s.mean()),
                   low_ttc_exposure=float(data.low_ttc_exposure.mean()),
                   low_thw_exposure=float(data.low_thw_exposure.mean()),
                   duration_s=float(data.duration_s.mean()), lane_changes=float(data.lane_changes.mean()),
                   ttc_applicable_states=int(data.ttc_applicable_states.sum()),
                   thw_applicable_states=int(data.thw_applicable_states.sum()),
                   total_steps=int(data.steps.sum()), responsive_probe_pairs=sum(responses),
                   near_minimum_speed_episodes=int((data.mean_speed_mps < 20.5).sum()),
                   **{f"{action}_fraction": float(data[f"{action}_actions"].sum() / data.steps.sum())
                      for action in ("left", "idle", "right", "faster", "slower")})
        summary.append(row)
        if label != "Frozen":
            m = json.loads(path.with_suffix(".json").read_text())
            log = model_root / "training" / m["run_id"]
            monitor = pd.read_csv(log / "monitor.csv", comment="#")
            progress = pd.read_csv(log / "progress.csv")
            assert np.isfinite(progress["train/loss"].dropna()).all()
            assert list(data.eval_seed) == list(range(config["evaluation"]["seed_start"], config["evaluation"]["seed_start"] + config["evaluation"]["episodes"]))
            assert (data[[f"{a}_actions" for a in ("left", "idle", "right", "faster", "slower")]].sum(axis=1) == data.steps).all()
            checks[label] = dict(model_sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
                                 initial_policy_sha256=m["initial_policy_sha256"],
                                 final_policy_sha256=m["final_policy_sha256"],
                                 additional_steps=m["actual_steps"], updates=m["gradient_updates"],
                                 elapsed_s=m["elapsed_s"], completed_training_episodes=len(monitor),
                                 first50_training_episode_length=float(monitor.l.head(50).mean()),
                                 last50_training_episode_length=float(monitor.l.tail(50).mean()),
                                 maximum_logged_loss=float(progress["train/loss"].max()))
    common_summary = compare_results(config, csv_paths=[evaluations[r] for r in REWARDS])
    paired = []
    for reference in ("Frozen", "M0"):
        for reward in REWARDS:
            if reward == reference:
                continue
            a, b = frames[reward], frames[reference]
            paired.append(dict(model=reward, reference=reference,
                               collisions_avoided=int(((a.collision == 0) & (b.collision == 1)).sum()),
                               additional_collisions=int(((a.collision == 1) & (b.collision == 0)).sum()),
                               speed_difference_mps=float((a.mean_speed_mps - b.mean_speed_mps).mean())))
    pd.DataFrame(summary).to_csv(root / "summary.csv", index=False)
    pd.DataFrame(paired).to_csv(root / "paired_comparisons.csv", index=False)
    check_close_leaders(models, config).to_csv(root / "close_leader_check.csv", index=False)
    data = pd.DataFrame(summary).set_index("model")
    fig, axes = plt.subplots(2, 2, figsize=(9, 7), layout="constrained")
    for ax, column, title in zip(axes.flat,
            ("collision_rate", "mean_speed_mps", "low_ttc_exposure", "low_thw_exposure"),
            ("Collision rate", "Mean episode speed (m/s)", "Low-TTC exposure (<1.5 s)", "Low-THW exposure (<3 s)")):
        bars = ax.bar(data.index, data[column], color=["#777777", "#4C78A8", "#F58518", "#54A24B"])
        ax.bar_label(bars, labels=[f"{v:.2f}" if column == "mean_speed_mps" else f"{v:.1%}" for v in data[column]], padding=3)
        ax.set(title=title, ylim=(0, 32 if column == "mean_speed_mps" else 1.1))
        ax.grid(axis="y", alpha=0.2)
        ax.set_axisbelow(True)
    fig.suptitle(f"Pretrained DQN: frozen reference and 5,000-step reward fine-tuning\nFine-tuning seed {args.seed}; 50 shared development traffic seeds (42000–42049)", fontsize=11)
    fig.supxlabel("Exposure = mean episode fraction among applicable states", fontsize=9)
    for suffix in ("png", "pdf"):
        fig.savefig(root / "figures" / f"pretrained_pilot.{suffix}", dpi=180)
    plt.close(fig)
    study.update(stage="complete", completed_utc=timestamp(), evaluations=evaluations,
                 standard_comparison=str(common_summary), summary=summary, paired_comparisons=paired,
                 close_leader_check=str(root / "close_leader_check.csv"),
                 verification=checks, training_elapsed_s=sum(m["elapsed_s"] for m in metadata))
    (root / "study.json").write_text(json.dumps(study, indent=2) + "\n")
    print(pd.DataFrame(summary).to_string(index=False), flush=True)
    print(pd.DataFrame(paired).to_string(index=False), flush=True)


if __name__ == "__main__":
    main()
