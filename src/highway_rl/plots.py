"""Compare recorded evaluation episodes and plot their matching training logs."""

import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

from .config import DEFAULT_CONFIG, REWARDS, load_config, seed_value, timestamp


def latest_evaluations(root, seed):
    paths = []
    for reward in REWARDS:
        candidates = list((Path(root) / "evaluation").glob(f"{reward}_seed{seed}_*_eval_*.csv"))
        if candidates:
            paths.append(max(candidates, key=lambda p: p.stem.split("_eval_")[-1]))
    if not paths:
        raise FileNotFoundError(f"No episode evaluations for training seed {seed}")
    return paths


def compare_results(config, *, seed=None, seeds=None, csv_paths=None):
    root = Path(config["output_dir"]).resolve()
    seed = config["training"]["seed"] if seed is None else seed
    seeds = [seed] if seeds is None else seeds
    paths = ([p for training_seed in seeds for p in latest_evaluations(root, training_seed)]
             if csv_paths is None else list(map(Path, csv_paths)))
    entries, signatures, seen = [], [], set()
    for path in paths:
        episodes = pd.read_csv(path)
        metadata = json.loads(path.with_suffix(".json").read_text(encoding="utf-8"))
        training = metadata["training"]
        reward = training["reward"]
        pair = (reward, training["train_seed"])
        if pair in seen:
            raise ValueError("Choose one evaluation file per reward and training seed")
        seen.add(pair)
        algorithm = training.get("algorithm", "PPO")
        parameters = ({"gamma": 0.99, "ent_coef": 0.0, **training["ppo"]}
                      if algorithm == "PPO" else training["dqn"])
        # Catch accidental comparisons of different traffic seeds, evaluation
        # thresholds, or training budgets. No statistical framework is needed.
        signatures.append((tuple(episodes["eval_seed"]),
                           metadata["evaluation"]["ttc_threshold_s"],
                           metadata["evaluation"]["thw_threshold_s"],
                           training["actual_steps"],
                           training.get("environment_id", "highway-v0"),
                           algorithm, json.dumps(parameters, sort_keys=True),
                           training.get("source", {}).get("sha256"),
                           training.get("initial_policy_sha256"),
                           json.dumps(training["native_environment"], sort_keys=True),
                           json.dumps(training["config"]["rewards"], sort_keys=True)))
        entries.append((episodes, metadata, path))
    if not entries:
        raise ValueError("At least one evaluation CSV is required")
    if any(signature != signatures[0] for signature in signatures[1:]):
        raise ValueError("Comparison requires matching evaluation seeds/thresholds, task, base reward, algorithm settings, pretrained initialization, safety parameters, and training budgets")
    reward_names = sorted({reward for reward, _ in seen})
    seed_sets = [{s for r, s in seen if r == reward} for reward in reward_names]
    if any(values != seed_sets[0] for values in seed_sets[1:]):
        raise ValueError("Each reward must have the same set of training seeds")
    entries.sort(key=lambda item: (item[1]["training"]["reward"], item[1]["training"]["train_seed"]))
    rows = []
    for episodes, metadata, path in entries:
        training = metadata["training"]
        row = {
            "reward": training["reward"], "train_seed": training["train_seed"],
            "model_id": training["run_id"], "training_steps": training["actual_steps"],
            "episodes": len(episodes), "collision_rate": episodes["collision"].mean(),
            "mean_speed_mps": episodes["mean_speed_mps"].mean(),
            "mean_steps": episodes["steps"].mean(),
        }
        for column in ("min_ttc_s", "min_thw_s", "low_ttc_exposure",
                       "low_thw_exposure", "duration_s", "lane_changes"):
            row[f"mean_{column}"] = episodes[column].mean()
        row.update(ttc_episodes=episodes["min_ttc_s"].count(),
                   thw_episodes=episodes["min_thw_s"].count(),
                   source_csv=str(path.resolve()))
        for column in ("left_actions", "idle_actions", "right_actions", "faster_actions", "slower_actions"):
            if column in episodes:
                row[column.replace("_actions", "_action_fraction")] = episodes[column].sum() / episodes["steps"].sum()
        rows.append(row)
    summary = pd.DataFrame(rows)
    seed_ids = sorted({s for _, s in seen})
    seed_label = "seed" + "-".join(map(str, seed_ids))
    tag = f"{seed_label}_{timestamp()}"
    evaluation_dir, figure_dir = root / "evaluation", root / "figures"
    evaluation_dir.mkdir(parents=True, exist_ok=True)
    figure_dir.mkdir(parents=True, exist_ok=True)
    summary_path = evaluation_dir / f"summary_{tag}.csv"
    summary.to_csv(summary_path, index=False)
    # Average model-level means equally across training seeds. Error bars below
    # show sample standard deviations across those seeds, not confidence bounds.
    metrics = [c for c in summary.select_dtypes("number").columns
               if c not in ("train_seed", "training_steps", "episodes")]
    grouped = summary.groupby("reward")[metrics]
    aggregate = grouped.mean()
    deviations = grouped.std()
    aggregate.insert(0, "training_seeds", len(seed_ids))
    aggregate.insert(1, "episodes_per_model", len(entries[0][0]))
    for column in ("collision_rate", "mean_speed_mps", "mean_low_ttc_exposure", "mean_low_thw_exposure"):
        aggregate[f"{column}_seed_std"] = deviations[column]
    aggregate.to_csv(evaluation_dir / f"aggregate_{tag}.csv")

    for column, ylabel, suffix in (
        ("collision_rate", "Collision rate", "collision_rate"),
        ("mean_speed_mps", "Mean episode speed (m/s)", "mean_speed"),
    ):
        fig, ax = plt.subplots(figsize=(5.5, 3.6), layout="constrained")
        colors = {"M0": "#4C78A8", "M1": "#F58518", "M2": "#54A24B"}
        ax.bar(aggregate.index, aggregate[column],
               yerr=deviations[column].fillna(0) if len(seed_ids) > 1 else None,
               capsize=4, color=[colors[r] for r in aggregate.index])
        if len(seed_ids) > 1:
            for reward in reward_names:
                values = summary.loc[summary.reward == reward, column]
                ax.scatter([reward] * len(values), values, color="black", s=20, zorder=3)
        ax.set(xlabel="Reward configuration", ylabel=ylabel)
        ax.set_title(f"{len(entries[0][0])} shared episodes/model; {len(seed_ids)} training seed(s)", fontsize=10)
        ax.grid(axis="y", alpha=0.25)
        ax.set_axisbelow(True)
        ax.spines[["top", "right"]].set_visible(False)
        if column == "collision_rate":
            ax.set_ylim(0, 1)
        fig.savefig(figure_dir / f"{suffix}_{tag}.png", dpi=180)
        plt.close(fig)

    fig, axes = plt.subplots(len(reward_names), 1, figsize=(7, 2.6 * len(reward_names)),
                             squeeze=False, layout="constrained")
    for _, metadata, _ in entries:
        training = metadata["training"]
        ax = axes[reward_names.index(training["reward"]), 0]
        monitor_path = Path(training.get("training_log_dir", root / "training" / training["run_id"])) / "monitor.csv"
        if not monitor_path.exists():
            monitor_path = (Path(metadata["model"]).parent.parent / "training"
                            / training["run_id"] / "monitor.csv")
        if monitor_path.exists():
            monitor = pd.read_csv(monitor_path, comment="#")
            steps = monitor["l"].cumsum()
            color = plt.get_cmap("tab10")(seed_ids.index(training["train_seed"]))
            ax.plot(steps, monitor["r"], alpha=0.1, color=color)
            ax.plot(steps, monitor["r"].rolling(5, min_periods=1).mean(), color=color,
                    label=f"Seed {training['train_seed']}: 5-episode mean")
            ax.legend(loc="best")
        else:
            ax.text(0.5, 0.5, "Training Monitor log unavailable", ha="center", transform=ax.transAxes)
        ax.set(title=training["reward"], xlabel="Environment steps", ylabel="Episode reward")
        ax.grid(alpha=0.25)
    fig.suptitle("Training rewards use different definitions; compare agents using evaluation metrics.",
                 fontsize=10)
    fig.savefig(figure_dir / f"training_rewards_{tag}.png", dpi=180)
    plt.close(fig)
    print(summary[["reward", "episodes", "collision_rate", "mean_speed_mps"]].to_string(index=False))
    print(f"Saved {summary_path}\nFigures: {figure_dir}")
    return summary_path


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    selection = parser.add_mutually_exclusive_group()
    selection.add_argument("--seed", type=seed_value)
    selection.add_argument("--seeds", nargs="+", type=seed_value)
    parser.add_argument("--output-dir", type=Path)
    parser.add_argument("--evaluations", nargs="+", type=Path,
                        help="specific episode CSVs; otherwise use latest evaluation per reward/seed")
    args = parser.parse_args(argv)
    config = load_config(args.config)
    if args.output_dir is not None:
        config["output_dir"] = str(args.output_dir)
    compare_results(config, seed=args.seed, seeds=args.seeds, csv_paths=args.evaluations)


if __name__ == "__main__":
    main()
