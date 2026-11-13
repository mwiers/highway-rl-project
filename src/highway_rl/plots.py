"""Report figures from saved CSVs only. Never import training/evaluation code."""

import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
from matplotlib import pyplot as plt

from .config import load_config, output_root
from .results import (aggregate_episodes, export_aggregation, load_saved_episodes,
                      read_run_evaluation)

COLORS = {"M0": "tab:blue", "M1": "tab:orange", "M2": "tab:green"}


def generate_figures(final_rows, validation_rows, directory):
    """Validate synthetic/empirical saved records, then exclusively create files."""
    final_seeds, summaries = aggregate_episodes(final_rows)
    validation_seeds, _ = aggregate_episodes(validation_rows)
    if any(r["evaluation_split"] != "final" for r in final_rows) or any(r["evaluation_split"] != "validation" for r in validation_rows):
        raise ValueError("Figures require separate final and validation records.")
    if {r["config_hash"] for r in final_rows} != {r["config_hash"] for r in validation_rows}:
        raise ValueError("Learning and final records must share the training configuration hash.")
    if {r["run_kind"] for r in final_rows} != {r["run_kind"] for r in validation_rows}:
        raise ValueError("Do not mix synthetic and empirical plotting inputs.")
    title_prefix = "SYNTHETIC TEST DATA — " if final_rows[0]["run_kind"] == "synthetic" else ""
    threshold_text = (f"TTC < {summaries[0]['ttc_threshold_s']:g} s; THW < {summaries[0]['thw_threshold_s']:g} s; "
                      f"{summaries[0]['n_training_seeds']} trained seeds/treatment")
    metric_labels = ("Collision episodes / all episodes",
                     "Low TTC / eligible-leader samples",
                     "Low THW / positive-speed leader samples")
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=False)
    figures = []
    try:
        fig, axes = plt.subplots(1, 3, figsize=(12, 3.6), constrained_layout=True)
        figures.append(fig)
        for ax, metric, label in zip(axes, ("collision_rate", "low_ttc_fraction", "low_thw_fraction"),
                                     metric_labels):
            groups = {}
            for row in validation_seeds:
                groups.setdefault((row["treatment"], row["training_seed"]), []).append(row)
            for (treatment, seed), points in sorted(groups.items()):
                points.sort(key=lambda r: r["timesteps"])
                ax.plot([r["timesteps"] for r in points],
                        [float("nan") if r[metric] is None else r[metric] for r in points],
                        color=COLORS[treatment], marker=".", alpha=0.75, label=f"{treatment}, seed {seed}")
            ax.set_xlabel("Actual training environment timesteps")
            ax.set_ylabel(label)
            ax.grid(alpha=0.2)
        axes[0].legend(fontsize="x-small")
        fig.suptitle(title_prefix + "Common validation; per-seed traces\n" + threshold_text)
        fig.savefig(directory / "learning_curves.png", dpi=180)

        fig, axes = plt.subplots(1, 3, figsize=(11, 3.5), constrained_layout=True)
        figures.append(fig)
        for ax, metric, label in zip(axes, ("collision_rate", "low_ttc_fraction", "low_thw_fraction"),
                                     metric_labels):
            for index, row in enumerate(summaries):
                value, sd = row[f"{metric}_mean"], row[f"{metric}_sd"]
                if value is None:
                    ax.text(index, 0, "NA", ha="center")
                else:
                    ax.bar(index, value, yerr=sd, color=COLORS[row["treatment"]], capsize=4)
            ax.set_xticks(range(len(summaries)), [r["treatment"] for r in summaries])
            ax.set_ylabel(label)
        episode_counts = ", ".join(f"{r['treatment']}: {r['n_episodes']} episodes" for r in summaries)
        fig.suptitle(title_prefix + "Held-out safety: training-seed means ± sample SD\n" + threshold_text + "; " + episode_counts)
        fig.savefig(directory / "safety_comparison.png", dpi=180)

        fig, ax = plt.subplots(figsize=(5.8, 4.2), constrained_layout=True)
        figures.append(fig)
        for row in final_seeds:
            ax.scatter(row["mean_speed_mps"], row["collision_rate"], color=COLORS[row["treatment"]], alpha=0.55, marker="x")
        for row in summaries:
            ax.errorbar(row["mean_speed_mps_mean"], row["collision_rate_mean"],
                        xerr=row["mean_speed_mps_sd"], yerr=row["collision_rate_sd"],
                        fmt="o", capsize=4, color=COLORS[row["treatment"]], label=row["treatment"])
        ax.set_xlabel("Mean ego longitudinal speed (m/s)")
        ax.set_ylabel("Collision episodes / all episodes")
        ax.set_title(title_prefix + "Held-out safety–efficiency; mean ± seed SD\n" + threshold_text, fontsize=9)
        ax.legend()
        ax.grid(alpha=0.2)
        fig.savefig(directory / "safety_efficiency.png", dpi=180)
    finally:
        for figure in figures:
            plt.close(figure)
    return [directory / name for name in ("learning_curves.png", "safety_comparison.png", "safety_efficiency.png")]


def main(argv=None):
    parser = argparse.ArgumentParser(description="Read saved experimental results and export tables/figures; never simulate.")
    parser.add_argument("--config", required=True)
    args = parser.parse_args(argv)
    config = load_config(args.config)
    root = output_root(config, args.config)
    try:
        final_rows = load_saved_episodes(root, "final", config)
        validation_rows = []
        for path in sorted((root / "runs").glob("*/seed_*/validation/*/episodes.csv")):
            if path.parent.name == "final" or path.parent.name.startswith("step_"):
                manifest = json.loads((path.parents[2] / "manifest.json").read_text(encoding="utf-8"))
                validation_rows.extend(read_run_evaluation(path, manifest, "validation"))
        if not validation_rows:
            raise ValueError("No saved common validation metrics exist for learning curves.")
        summaries, figures = root / "summaries" / "final", root / "figures"
        if summaries.exists() or figures.exists():
            raise FileExistsError("Report exports already exist; choose a new output location explicitly.")
        # Validate both inputs before any report artifact is created.
        aggregate_episodes(final_rows)
        aggregate_episodes(validation_rows)
        generate_figures(final_rows, validation_rows, figures)
        export_aggregation(final_rows, summaries)
    except (ValueError, OSError) as error:
        parser.exit(2, f"error: {error}\n")


if __name__ == "__main__":
    main()
