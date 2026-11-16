"""Combine the fixed 5,000-step seed-0/1/2 experiments and audit reward signals."""

import hashlib
import json
from pathlib import Path

import gymnasium as gym
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from stable_baselines3 import DQN
import torch

from highway_rl.config import load_config, timestamp
from highway_rl.environment import make_env
from highway_rl.evaluate import rollout_episodes
from highway_rl.plots import compare_results
from highway_rl.rewards import linear_penalty, shaped_reward
from highway_rl.safety import SafetySample, calculate_safety
from review_pretrained_results import check_close_leaders


class RewardAudit(gym.Wrapper):
    """Observe the existing reward calculation without changing transitions."""

    def __init__(self, env, reward, parameters):
        super().__init__(env)
        self.reward_name, self.parameters, self.rows = reward, parameters, []

    def step(self, action):
        observation, reward, terminated, truncated, info = self.env.step(action)
        sample = SafetySample(info["ttc_s"], info["thw_s"])
        baseline = info["baseline_reward"]
        expected = shaped_reward(baseline, sample, self.reward_name, self.parameters)
        assert np.isclose(reward, expected)
        ttc_cost = self.parameters["ttc_weight"] * linear_penalty(sample.ttc_s, self.parameters["ttc_threshold_s"])
        thw_cost = self.parameters["thw_weight"] * linear_penalty(sample.thw_s, self.parameters["thw_threshold_s"])
        self.rows.append(dict(baseline=baseline, reward=reward,
                              potential_ttc_penalty=ttc_cost, potential_thw_penalty=thw_cost,
                              thw_penalty_active=int(thw_cost > 0),
                              ttc_penalty_active=int(ttc_cost > 0),
                              potential_m2_floor=int(baseline - ttc_cost - thw_cost < 0)))
        return observation, reward, terminated, truncated, info


def main():
    import argparse
    argparse.ArgumentParser(description=__doc__).parse_args()
    torch.set_num_threads(1)
    config = load_config("experiments/05_pretrained_finetuning_5k/configs/pretrained.yaml")
    base = Path(config["output_dir"])
    root = base / "repeats"
    manifest = json.loads((root / "study.json").read_text())
    studies = {0: json.loads((base / "study.json").read_text())}
    for seed in (1, 2):
        studies[seed] = json.loads((root / f"seed{seed}" / "study.json").read_text())
    assert all(study["stage"] == "complete" for study in studies.values())
    summaries, pairs, controlled, checks, metadata, evaluations, audit_rows = [], [], [], [], [], [], []
    manifest.update(stage="analysis", models={}, evaluations={})
    for seed, study in studies.items():
        for row in study["summary"]:
            if row["model"] != "Frozen":
                summaries.append(dict(train_seed=seed, **row))
        pairs.extend(dict(train_seed=seed, **row) for row in study["paired_comparisons"])
        close = pd.read_csv(study["close_leader_check"])
        if seed != 0:
            close = close[close.model != "Frozen"].copy()
        close.insert(0, "train_seed", seed)
        controlled.append(close)
        for reward, path in study["models"].items():
            path = Path(path)
            m = json.loads(path.with_suffix(".json").read_text())
            metadata.append(m)
            assert m["actual_steps"] == m["requested_steps"] == 5000
            assert m["gradient_updates"] == 4900 and m["train_seed"] == seed
            assert m["initial_replay_size"] == m["initial_optimizer_states"] == 0
            assert m["source"]["sha256"] == config["pretrained"]["sha256"]
            evaluation = study["evaluations"][reward]
            data = pd.read_csv(evaluation)
            assert len(data) == 50 and data.eval_seed.tolist() == list(range(42000, 42050))
            evaluations.append(evaluation)
            log = base / "training" / m["run_id"]
            monitor = pd.read_csv(log / "monitor.csv", comment="#")
            progress = pd.read_csv(log / "progress.csv")
            assert np.isfinite(progress["train/loss"].dropna()).all()
            checks.append(dict(reward=reward, train_seed=seed, additional_steps=5000,
                               updates=m["gradient_updates"], seconds=m["elapsed_s"],
                               decisions_per_second=5000 / m["elapsed_s"],
                               initial_policy_sha256=m["initial_policy_sha256"],
                               final_policy_sha256=m["final_policy_sha256"],
                               zip_sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
                               completed_training_episodes=len(monitor),
                               first50_mean_episode_length=float(monitor.l.head(50).mean()),
                               last50_mean_episode_length=float(monitor.l.tail(50).mean()),
                               first5_logged_mean_loss=float(progress["train/loss"].dropna().head(5).mean()),
                               last5_logged_mean_loss=float(progress["train/loss"].dropna().tail(5).mean())))
            key = f"{reward}_seed{seed}"
            manifest["models"][key], manifest["evaluations"][key] = str(path), evaluation
            # Five already-used development episodes supply descriptive reward
            # diagnostics only; the 50-episode performance scores above are reused.
            model = DQN.load(path, device="cpu")
            env = RewardAudit(make_env(m["config"], reward), reward, config["rewards"])
            try:
                rollout_episodes(model, env, m, config["evaluation"], 5, 42000)
                audit = pd.DataFrame(env.rows)
                audit_row = dict(reward=reward, train_seed=seed, episodes=5, decisions=len(audit))
                for column in audit:
                    audit_row[column + "_mean"] = float(audit[column].mean())
                    audit_row[column + "_state_std"] = float(audit[column].std(ddof=0))
                audit_rows.append(audit_row)
            finally:
                env.close()
    assert len({m["initial_policy_sha256"] for m in metadata}) == 1
    assert len({m["final_policy_sha256"] for m in metadata}) == 9
    for field in ("native_environment", "dqn", "versions"):
        assert len({json.dumps(m[field], sort_keys=True) for m in metadata}) == 1
    standard = compare_results(config, csv_paths=evaluations)
    summary = pd.DataFrame(summaries).sort_values(["model", "train_seed"])
    summary.to_csv(root / "summary_by_seed.csv", index=False)
    pd.DataFrame(pairs).to_csv(root / "paired_comparisons.csv", index=False)
    pd.concat(controlled, ignore_index=True).to_csv(root / "close_leader_checks.csv", index=False)
    pd.DataFrame(checks).to_csv(root / "training_diagnostics.csv", index=False)
    pd.DataFrame(audit_rows).to_csv(root / "reward_diagnostics.csv", index=False)
    metrics = ["collision_rate", "mean_speed_mps", "low_ttc_exposure", "low_thw_exposure", "lane_changes", "duration_s"]
    group = summary.groupby("model")
    aggregate = group[metrics].agg(["mean", "std"])
    aggregate.columns = ["_".join(column) for column in aggregate.columns]
    aggregate["collisions"] = group.collisions.sum()
    aggregate["model_episodes"] = group.episodes.sum()
    aggregate["fine_tuning_seeds"] = 3
    aggregate.to_csv(root / "aggregate.csv")
    frozen = next(row for row in studies[0]["summary"] if row["model"] == "Frozen")
    pd.DataFrame([frozen]).to_csv(root / "frozen_reference.csv", index=False)
    native = metadata[0]["native_environment"]
    examples = []
    for speed in (20, 25, 30):
        speed_fraction = np.clip((speed - native["reward_speed_range"][0]) / np.diff(native["reward_speed_range"])[0], 0, 1)
        baseline = (native["right_lane_reward"] / 2 + native["high_speed_reward"] * speed_fraction - native["collision_reward"]) / (native["high_speed_reward"] + native["right_lane_reward"] - native["collision_reward"])
        sample = calculate_safety(20, speed, 20)
        examples.append(dict(clearance_m=20, ego_speed_mps=speed, lead_speed_mps=20,
                             ttc_s=sample.ttc_s, thw_s=sample.thw_s,
                             **{r: shaped_reward(baseline, sample, r, config["rewards"]) for r in ("M0", "M1", "M2")}))
    pd.DataFrame(examples).to_csv(root / "reward_scale_example.csv", index=False)
    forced = [check_close_leaders({r: None for r in ("M0", "M1", "M2")}, config, forced_action=a)
              for a in range(5)]
    pd.concat(forced, ignore_index=True).rename(columns={"model": "reward_variant"}).to_csv(
        root / "counterfactual_actions.csv", index=False)
    figures = root / "figures"
    figures.mkdir(exist_ok=True)
    fig, axes = plt.subplots(2, 2, figsize=(10, 7), layout="constrained")
    for ax, metric, title in zip(axes.flat, metrics[:4],
            ("Collision rate", "Mean episode speed (m/s)", "Low-TTC exposure (<1.5 s)", "Low-THW exposure (<3 s)")):
        means, deviations = aggregate[metric + "_mean"], aggregate[metric + "_std"]
        bars = ax.bar(aggregate.index, means, yerr=deviations, capsize=4,
                      color=["#4C78A8", "#F58518", "#54A24B"])
        for index, reward in enumerate(aggregate.index):
            ax.scatter(index + np.linspace(-0.09, 0.09, 3), summary.loc[summary.model == reward, metric], color="black", s=20, zorder=3)
        ax.axhline(frozen[metric], color="#777777", linestyle="--", label="Frozen reference")
        ax.set(title=title, ylim=(0, 32 if metric == "mean_speed_mps" else 1.1))
        ax.grid(axis="y", alpha=0.2)
        ax.set_axisbelow(True)
    axes[0, 0].legend(fontsize=8)
    fig.suptitle("Pretrained DQN: 5,000 additional steps per model\n3 fine-tuning seeds × 50 shared development traffic seeds", fontsize=12)
    fig.supxlabel("Dots: individual fine-tuning seeds; error bars: sample SD across 3 seeds. Exposure uses applicable states.", fontsize=9)
    for suffix in ("png", "pdf"):
        fig.savefig(figures / f"three_seed_comparison.{suffix}", dpi=180)
    plt.close(fig)
    manifest.update(stage="complete", completed_utc=timestamp(), standard_comparison=str(standard),
                    aggregate=aggregate.reset_index().to_dict("records"),
                    training_seconds_new=sum(m["elapsed_s"] for m in metadata if m["train_seed"] in (1, 2)),
                    training_seconds_all=sum(m["elapsed_s"] for m in metadata))
    (root / "study.json").write_text(json.dumps(manifest, indent=2) + "\n")
    print(summary[["model", "train_seed", "collisions", *metrics[:4]]].to_string(index=False), flush=True)
    print(aggregate.to_string(), flush=True)


if __name__ == "__main__":
    main()
