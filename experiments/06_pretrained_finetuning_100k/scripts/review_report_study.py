"""Evaluate the frozen 100k study, assess development stability, and report test results."""

import argparse
from datetime import datetime
from contextlib import redirect_stdout
from copy import deepcopy
import hashlib
import json
from pathlib import Path
import sys
from zipfile import ZipFile, ZIP_DEFLATED

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from stable_baselines3 import DQN
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "scripts"))

from audit_pretrained import probe
from review_pretrained_results import check_close_leaders
from review_pretrained_repeats import RewardAudit
from run_report_study import exclusive_lock, write_json
from highway_rl.config import load_config, timestamp
from highway_rl.environment import make_env
from highway_rl.evaluate import evaluate_model, rollout_episodes
from highway_rl.fine_tune import policy_digest
from highway_rl.plots import compare_results

METRICS = ["collision_rate", "mean_speed_mps", "low_ttc_exposure", "low_thw_exposure", "duration_s", "lane_changes"]
COLORS = {"M0": "#4C78A8", "M1": "#F58518", "M2": "#54A24B"}


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def safe_json(value):
    if isinstance(value, dict):
        return {str(k): safe_json(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [safe_json(v) for v in value]
    if isinstance(value, (float, np.floating)):
        return float(value) if np.isfinite(value) else None
    if isinstance(value, np.integer):
        return int(value)
    return value


def summary(data, reward, seed, steps, split, model):
    def mean(column):
        return float(data[column].mean()) if data[column].notna().any() else None
    return dict(reward=reward, train_seed=seed, additional_steps=steps, split=split,
                model=str(model), episodes=len(data), collisions=int(data.collision.sum()),
                collision_rate=mean("collision"), mean_speed_mps=mean("mean_speed_mps"),
                low_ttc_exposure=mean("low_ttc_exposure"), low_thw_exposure=mean("low_thw_exposure"),
                min_ttc_s=mean("min_ttc_s"), min_thw_s=mean("min_thw_s"),
                duration_s=mean("duration_s"), lane_changes=mean("lane_changes"),
                ttc_episodes=int(data.min_ttc_s.notna().sum()), thw_episodes=int(data.min_thw_s.notna().sum()),
                total_steps=int(data.steps.sum()), near_minimum_speed_episodes=int((data.mean_speed_mps < 20.5).sum()),
                all_slower_episodes=int((data.slower_actions == data.steps).sum()),
                all_faster_episodes=int((data.faster_actions == data.steps).sum()),
                **{f"{a}_fraction": float(data[f"{a}_actions"].sum() / data.steps.sum())
                   for a in ("left", "idle", "right", "faster", "slower")})


def validate_episodes(data, settings):
    assert len(data) == settings["episodes"]
    assert data.eval_seed.tolist() == list(range(settings["seed_start"], settings["seed_start"] + settings["episodes"]))
    assert data.collision.isin([0, 1]).all()
    assert (data.steps > 0).all() and (data.steps <= 30).all()
    assert np.isfinite(data.mean_speed_mps).all()
    np.testing.assert_allclose(data.duration_s, data.steps)
    assert (data[[f"{a}_actions" for a in ("left", "idle", "right", "faster", "slower")]].sum(axis=1) == data.steps).all()
    for metric in ("ttc", "thw"):
        count = data[f"{metric}_applicable_states"]
        assert ((count >= 0) & (count <= data.steps)).all()
        assert data.loc[count == 0, f"min_{metric}_s"].isna().all()
        assert data.loc[count == 0, f"low_{metric}_exposure"].isna().all()
        assert data[f"low_{metric}_exposure"].dropna().between(0, 1).all()


def cached_evaluation(config, root, path, reward, seed, steps, split, index, progress=None):
    """Shared deterministic evaluation used by the development watcher and final review."""
    key = f"{split}/{reward}_seed{seed}/step{steps}"
    settings = config["study"][split]
    if progress is not None:
        progress(key, len(index))
    reused = key in index
    if reused:
        entry = index[key]
        assert entry["model_sha256"] == sha256(path) and entry["csv_sha256"] == sha256(entry["csv"])
        csv_path = Path(entry["csv"])
        assert entry["metadata_sha256"] == sha256(csv_path.with_suffix(".json"))
    else:
        with (root / "console" / "evaluation.log").open("a", encoding="utf-8") as stream, redirect_stdout(stream):
            csv_path = evaluate_model(path, config, episodes=settings["episodes"], seed_start=settings["seed_start"])
        index[key] = dict(model=str(path), model_sha256=sha256(path), csv=str(csv_path),
                          csv_sha256=sha256(csv_path), metadata_sha256=sha256(csv_path.with_suffix(".json")),
                          split=split, settings=settings)
        write_json(root / "evaluation" / "index.json", index)
    data = pd.read_csv(csv_path)
    validate_episodes(data, settings)
    row = summary(data, reward, seed, steps, split, path)
    print(f"{'REUSED' if reused else 'EVALUATED'} {key}: collisions={row['collisions']}/{len(data)}, speed={row['mean_speed_mps']:.3f} m/s", flush=True)
    return row, data, str(csv_path)


def aggregate(data, by):
    grouped = data.groupby(by)
    result = grouped[METRICS].agg(["mean", "std"])
    result.columns = ["_".join(item) for item in result.columns]
    result["collisions"] = grouped.collisions.sum()
    result["model_episodes"] = grouped.episodes.sum()
    result["training_seeds"] = grouped.train_seed.nunique()
    return result.reset_index()


def convergence_assessment(development, plan):
    late_steps = plan["checkpoint_steps"]
    limits = {"collision_rate": plan["collision_range_pp"] / 100,
              "mean_speed_mps": plan["speed_range_mps"],
              "low_ttc_exposure": plan["low_ttc_range_pp"] / 100,
              "low_thw_exposure": plan["low_thw_range_pp"] / 100}
    result = {}
    late = development[development.additional_steps.isin(late_steps)]
    for reward, rows in late.groupby("reward"):
        means = rows.groupby("additional_steps")[list(limits)].mean().reindex(late_steps)
        ranges = {key: float(means[key].max() - means[key].min()) if means[key].notna().all() else None for key in limits}
        aggregate_pass = all(value is not None and value <= limits[key] + 1e-12 for key, value in ranges.items())
        seed_details = []
        for seed, sample in rows.groupby("train_seed"):
            values = sample.set_index("additional_steps").reindex(late_steps)
            spread = {key: float(values[key].max() - values[key].min()) if values[key].notna().all() else None for key in limits}
            passed = all(v is not None and v <= limits[k] + 1e-12 for k, v in spread.items())
            seed_details.append(dict(train_seed=int(seed), ranges=spread, within_tolerances=passed))
        all_seeds = all(item["within_tolerances"] for item in seed_details)
        label = ("consistent practical late plateau" if aggregate_pass and all_seeds else
                 "aggregate plateau with individual-seed instability" if aggregate_pass else
                 "convergence not established within the fixed budget")
        result[reward] = dict(assessment=label, aggregate_ranges=ranges,
                              aggregate_within_tolerances=aggregate_pass,
                              all_seeds_within_tolerances=all_seeds, seeds=seed_details,
                              late_checkpoint_steps=late_steps, limits=limits,
                              caveat="Descriptive engineering stability only; not statistical proof or global optimality")
    return result


def plots(root, development, test, frozen_dev, frozen_test):
    figures = root / "figures"
    figures.mkdir(exist_ok=True)
    titles = ("Collision rate", "Mean episode speed (m/s)", "Low-TTC exposure (<1.5 s)", "Low-THW exposure (<3 s)")
    fig, axes = plt.subplots(2, 2, figsize=(11, 8), layout="constrained")
    for ax, metric, title in zip(axes.flat, METRICS[:4], titles):
        for reward, rows in development.groupby("reward"):
            for _, sample in rows.groupby("train_seed"):
                sample = sample.sort_values("additional_steps")
                ax.plot(sample.additional_steps, sample[metric], color=COLORS[reward], alpha=0.2, linewidth=1)
            values = rows.groupby("additional_steps")[metric].agg(["mean", "std"])
            ax.errorbar(values.index, values["mean"], yerr=values["std"].fillna(0), color=COLORS[reward],
                        label=reward, marker="o", capsize=3)
        ax.axhline(frozen_dev[metric], color="#777777", linestyle="--", label="Frozen reference")
        ax.set(title=title, xlabel="Additional training steps")
        if metric != "mean_speed_mps":
            ax.set_ylim(0, 1)
        ax.grid(alpha=0.2)
    axes[0, 0].legend(fontsize=8)
    fig.suptitle("Development convergence: 3 training seeds × 50 shared scenarios\nFaint lines: individual seeds; error bars: sample SD across seeds", fontsize=12)
    for suffix in ("png", "pdf"):
        fig.savefig(figures / f"development_convergence.{suffix}", dpi=180)
    plt.close(fig)
    fig, axes = plt.subplots(2, 2, figsize=(10, 8), layout="constrained")
    for ax, metric, title in zip(axes.flat, METRICS[:4], titles):
        values = test.groupby("reward")[metric].agg(["mean", "std"])
        ax.bar(values.index, values["mean"], yerr=values["std"].fillna(0), capsize=4, color=[COLORS[r] for r in values.index])
        for i, reward in enumerate(values.index):
            ax.scatter(i + np.linspace(-0.08, 0.08, 3), test.loc[test.reward == reward, metric], color="black", s=20, zorder=3)
        ax.axhline(frozen_test[metric], color="#777777", linestyle="--", label="Frozen reference")
        ax.set(title=title, ylim=(0, 32 if metric == "mean_speed_mps" else 1.1))
        ax.grid(axis="y", alpha=0.2)
        ax.set_axisbelow(True)
    axes[0, 0].legend(fontsize=8)
    fig.suptitle("Final 100k-step models: 3 training seeds × 100 reserved test scenarios\nDots: seed means; error bars: sample SD; exposures use applicable states", fontsize=12)
    for suffix in ("png", "pdf"):
        fig.savefig(figures / f"final_test_comparison.{suffix}", dpi=180)
    plt.close(fig)


def review(config):
    torch.set_num_threads(1)
    root = Path(config["output_dir"]).resolve()
    state_path = root / "study.json"
    state = json.loads(state_path.read_text())
    protocol = json.loads((root / "protocol.json").read_text())
    assert protocol["config"] == config
    assert len(state["runs"]) == 9 and all(v["stage"] == "complete" for v in state["runs"].values())
    metadata = {key: json.loads(Path(run["model"]).with_suffix(".json").read_text()) for key, run in state["runs"].items()}
    training_checks = []
    for meta in metadata.values():
        assert meta["actual_steps"] == 100000 and meta["gradient_updates"] == 99900
        assert meta["initial_replay_size"] == meta["initial_optimizer_states"] == 0
        assert meta["source"]["sha256"] == config["pretrained"]["sha256"]
        log = Path(meta["training_log_dir"])
        progress_data = pd.read_csv(log / "progress.csv")
        losses = progress_data["train/loss"].dropna()
        assert len(losses) and np.isfinite(losses).all(), meta["run_id"]
        final_model = DQN.load(state["runs"][f"{meta['reward']}_seed{meta['train_seed']}"]["model"], device="cpu")
        assert all(torch.isfinite(tensor).all().item() for tensor in final_model.policy.state_dict().values())
        monitor = pd.read_csv(log / "monitor.csv", comment="#")
        training_checks.append(dict(reward=meta["reward"], train_seed=meta["train_seed"],
                                    elapsed_s=meta["elapsed_s"], gradient_updates=meta["gradient_updates"],
                                    initial_policy_sha256=meta["initial_policy_sha256"], final_policy_sha256=meta["final_policy_sha256"],
                                    model_sha256=meta["model_sha256"], replay_buffer_sha256=meta["replay_buffer_sha256"],
                                    completed_training_episodes=len(monitor),
                                    last50_mean_training_episode_length=float(monitor.l.tail(50).mean()),
                                    last5_mean_td_loss=float(losses.tail(5).mean()), all_logged_losses_finite=True,
                                    final_parameters_finite=True))
        for step, path in meta["intermediate_checkpoints"].items():
            saved = json.loads(Path(path).with_suffix(".json").read_text())
            assert saved["actual_steps"] == int(step) and saved["gradient_updates"] == int(step) - 100
            assert sha256(path) == saved["model_sha256"]
    assert len({m["initial_policy_sha256"] for m in metadata.values()}) == 1
    assert len({m["final_policy_sha256"] for m in metadata.values()}) == 9
    for field in ("native_environment", "dqn", "versions"):
        assert len({json.dumps(m[field], sort_keys=True) for m in metadata.values()}) == 1
    evaluation_dir = root / "evaluation"
    evaluation_dir.mkdir(exist_ok=True)
    index_path = evaluation_dir / "index.json"
    index = json.loads(index_path.read_text()) if index_path.exists() else {}
    console = root / "console" / "evaluation.log"

    def progress(key, count):
        state.update(stage=f"evaluation_{key.split('/')[0]}", current_evaluation=key, updated_utc=timestamp(),
                     evaluations_completed=count)
        write_json(state_path, state)

    def evaluate(path, reward, seed, steps, split):
        return cached_evaluation(config, root, path, reward, seed, steps, split, index, progress)

    frozen_path = Path(config["study"]["frozen_model"])
    frozen = DQN.load(frozen_path, device="cpu")
    assert policy_digest(frozen) == next(iter(metadata.values()))["initial_policy_sha256"]
    development, test_rows, frames, test_paths, emergency = [], [], {}, [], []
    frozen_dev, _, _ = evaluate(frozen_path, "Frozen", -1, 0, "development")
    frozen_checks = check_close_leaders({"Frozen": frozen_path}, config)
    frozen_checks.insert(0, "additional_steps", 0)
    frozen_checks.insert(0, "train_seed", -1)
    emergency.append(frozen_checks)
    frozen_probe_dir = root / "probes" / "step000000"
    frozen_probe_dir.mkdir(parents=True, exist_ok=True)
    probe(frozen, config, frozen_probe_dir / "Frozen.csv")
    for steps in config["training"]["checkpoint_steps"]:
        for key, meta in metadata.items():
            path = Path(meta["intermediate_checkpoints"][str(steps)])
            row, _, _ = evaluate(path, meta["reward"], meta["train_seed"], steps, "development")
            development.append(row)
            destination = root / "probes" / f"step{steps:06d}"
            destination.mkdir(parents=True, exist_ok=True)
            model = DQN.load(path, device="cpu")
            probe(model, config, destination / f"{key}.csv")
            checks = check_close_leaders({meta["reward"]: path}, config)
            checks.insert(0, "additional_steps", steps)
            checks.insert(0, "train_seed", meta["train_seed"])
            emergency.append(checks)
    development = pd.DataFrame(development)
    development.to_csv(evaluation_dir / "development_by_model.csv", index=False)
    aggregate(development, ["reward", "additional_steps"]).to_csv(evaluation_dir / "development_aggregate.csv", index=False)
    stability = convergence_assessment(development, config["study"]["convergence"])
    write_json(evaluation_dir / "convergence_assessment.json", safe_json(stability))
    # The fixed final budget is used regardless of the development result.
    # Reserved test scenarios are accessed only after all nine arms completed.
    frozen_test, frozen_data, _ = evaluate(frozen_path, "Frozen", -1, 0, "test")
    for key, meta in metadata.items():
        path = Path(state["runs"][key]["model"])
        row, data, csv_path = evaluate(path, meta["reward"], meta["train_seed"], 100000, "test")
        test_rows.append(row)
        frames[key] = data.set_index("eval_seed")
        test_paths.append(csv_path)
    test = pd.DataFrame(test_rows)
    test.to_csv(evaluation_dir / "test_by_model.csv", index=False)
    final_aggregate = aggregate(test, ["reward"])
    final_aggregate.to_csv(evaluation_dir / "test_aggregate.csv", index=False)
    pd.DataFrame([frozen_dev, frozen_test]).to_csv(evaluation_dir / "frozen_reference.csv", index=False)
    paired = []
    for key, frame in frames.items():
        reward, seed = metadata[key]["reward"], metadata[key]["train_seed"]
        references = {"Frozen": frozen_data.set_index("eval_seed")}
        if reward != "M0":
            references["M0"] = frames[f"M0_seed{seed}"]
        for label, reference in references.items():
            paired.append(dict(reward=reward, train_seed=seed, reference=label,
                               collisions_avoided=int(((frame.collision == 0) & (reference.collision == 1)).sum()),
                               additional_collisions=int(((frame.collision == 1) & (reference.collision == 0)).sum()),
                               speed_difference_mps=float((frame.mean_speed_mps - reference.mean_speed_mps).mean())))
    pd.DataFrame(paired).to_csv(evaluation_dir / "paired_test_comparisons.csv", index=False)
    diagnostics = root / "diagnostics"
    diagnostics.mkdir(exist_ok=True)
    pd.DataFrame(training_checks).to_csv(diagnostics / "training_verification.csv", index=False)
    pd.concat(emergency, ignore_index=True).to_csv(diagnostics / "emergency_by_checkpoint.csv", index=False)
    prefix_comparisons = []
    for key, meta in metadata.items():
        pilots = sorted(Path("experiments/05_pretrained_finetuning_5k/results/models").glob(f"{key}_*.json"))
        if pilots:
            pilot = json.loads(pilots[-1].read_text())
            current = json.loads(Path(meta["intermediate_checkpoints"]["5000"]).with_suffix(".json").read_text())
            prefix_comparisons.append(dict(reward=meta["reward"], train_seed=meta["train_seed"],
                                           pilot_policy_sha256=pilot["final_policy_sha256"],
                                           report_5000_policy_sha256=current["final_policy_sha256"],
                                           identical=pilot["final_policy_sha256"] == current["final_policy_sha256"]))
    pd.DataFrame(prefix_comparisons).to_csv(diagnostics / "pilot_prefix_comparison.csv", index=False)
    audit_rows = []
    for key, meta in metadata.items():
        env = RewardAudit(make_env(config, meta["reward"]), meta["reward"], config["rewards"])
        try:
            model = DQN.load(state["runs"][key]["model"], device="cpu")
            with console.open("a", encoding="utf-8") as stream, redirect_stdout(stream):
                rollout_episodes(model, env, meta, config["evaluation"], 5, 42000)
            audit = pd.DataFrame(env.rows)
            record = dict(reward=meta["reward"], train_seed=meta["train_seed"], episodes=5, decisions=len(audit))
            record.update({column + "_mean": float(audit[column].mean()) for column in audit})
            audit_rows.append(record)
        finally:
            env.close()
    pd.DataFrame(audit_rows).to_csv(diagnostics / "reward_audit.csv", index=False)
    standard = compare_results(config, csv_paths=test_paths)
    plots(root, development, test, frozen_dev, frozen_test)
    write_report(root, config, final_aggregate, test, frozen_test, stability, metadata)
    analysis_sources = [Path(__file__), Path("experiments/06_pretrained_finetuning_100k/scripts/watch_report_development.py"), Path("scripts/audit_pretrained.py"),
                        Path("scripts/review_pretrained_results.py"), Path("scripts/review_pretrained_repeats.py")]
    with ZipFile(root / "provenance" / "analysis_source.zip", "w", ZIP_DEFLATED) as archive:
        for path in analysis_sources:
            archive.write(path, path.name)
    state.update(stage="complete", completed_utc=timestamp(), evaluations=index,
                 standard_comparison=str(standard), development_convergence=stability,
                 test_aggregate=final_aggregate.to_dict("records"), frozen_test=frozen_test,
                 report=str(root / "report.md"), analysis_source_hashes={str(p): sha256(p) for p in analysis_sources},
                 training_seconds=sum(m["elapsed_s"] for m in metadata.values()))
    write_json(state_path, safe_json(state))
    print("REPORT STUDY COMPLETE", flush=True)
    print(final_aggregate.to_string(index=False), flush=True)


def write_report(root, config, aggregate_data, test, frozen, stability, metadata):
    """Write results only; the study protocol owns methodological detail."""
    execution = json.loads((root / "study.json").read_text())
    started = datetime.strptime(execution["started_utc"], "%Y%m%dT%H%M%S%fZ")
    finished = datetime.strptime(execution["training_complete_utc"], "%Y%m%dT%H%M%S%fZ")
    lines = ["# Final 100k-step reward comparison", "",
             "All nine models completed 100,000 additional steps and 99,900 new updates each. "
             f"Parallel training wall time was {(finished-started).total_seconds()/3600:.2f} hours. "
             "[Protocol](../docs/report_study_protocol.md) covers the fixed design and controls.", "",
             "## Reserved-test results", "",
             "| Reward | Collisions / 300 model-episodes | Collision rate +/- seed SD | Speed (m/s) | Low-TTC exposure | Low-THW exposure |",
             "|---|---:|---:|---:|---:|---:|"]
    for _, row in aggregate_data.iterrows():
        lines.append(f"| {row.reward} | {int(row.collisions)}/300 | {row.collision_rate_mean:.2%} +/- {100*row.collision_rate_std:.2f} pp | {row.mean_speed_mps_mean:.3f} | {row.low_ttc_exposure_mean:.2%} | {row.low_thw_exposure_mean:.2%} |")
    lines += ["", f"Frozen reference, evaluated once: {frozen['collisions']}/100 collisions, "
              f"{frozen['mean_speed_mps']:.3f} m/s. The same 100 traffic scenarios were reused "
              "across three training seeds per reward. These are 300 model-episodes, not 300 "
              "independent traffic cases. SD describes training-seed variation, not confidence bounds.", ""]
    values = aggregate_data.set_index("reward")
    control = values.loc["M0"]
    for reward in ("M1", "M2"):
        value = values.loc[reward]
        paired = test[test.reward == reward].set_index("train_seed").collision_rate - test[test.reward == "M0"].set_index("train_seed").collision_rate
        lines.append(f"{reward} versus M0: collision change {100*(value.collision_rate_mean-control.collision_rate_mean):+.2f} pp; "
                     f"speed change {100*(value.mean_speed_mps_mean/control.mean_speed_mps_mean-1):+.2f}%; "
                     f"fewer collisions in {int((paired < 0).sum())}/3 seeds.")
    winner = values.collision_rate_mean.idxmin()
    lines += ["", f"{winner} had the lowest observed collision rate. Adding the THW term changed "
              f"M2 headway exposure by {100*(values.loc['M2','low_thw_exposure_mean']-values.loc['M1','low_thw_exposure_mean']):+.2f} pp versus M1; "
              f"collision counts were {int(values.loc['M1','collisions'])}/300 for M1 and {int(values.loc['M2','collisions'])}/300 for M2. "
              "Assess collision occurrence alongside the longitudinal risk proxies. "
              "The saved data do not identify the collision mechanisms.", "",
              "[Individual model results](evaluation/test_by_model.csv) and "
              "[paired outcomes](evaluation/paired_test_comparisons.csv) retain seed-level details.", "",
              "## Longer training and late stability", "",
              "| Reward | Late-stage assessment | Collision range (pp) | Speed range (m/s) |",
              "|---|---|---:|---:|"]
    for reward, item in stability.items():
        ranges = item["aggregate_ranges"]
        lines.append(f"| {reward} | {item['assessment']} | {100*ranges['collision_rate']:.2f} | {ranges['mean_speed_mps']:.3f} |")
    misses = []
    for reward, item in stability.items():
        for seed in item["seeds"]:
            for metric, spread in seed["ranges"].items():
                if spread is not None and spread > item["limits"][metric] + 1e-12:
                    scale, unit = (1, "m/s") if metric == "mean_speed_mps" else (100, "pp")
                    misses.append(f"{reward} seed {seed['train_seed']}: {metric} range {scale*spread:.2f} {unit}")
    lines += ["", "Ranges use 50k/75k/100k development checkpoints. Individual-seed tolerance misses: "
              + ("; ".join(misses) if misses else "none") + ". These are practical stability checks, "
              "not proof of statistical convergence or optimality.", "",
              "Matched development cases show the effect of training budget:", "",
              "| Reward | 5k collisions | 100k collisions | Speed change (m/s) |",
              "|---|---:|---:|---:|"]
    development = pd.read_csv(root / "evaluation/development_by_model.csv")
    matched = development.groupby(["reward", "additional_steps"])[METRICS].mean()
    for reward in ("M0", "M1", "M2"):
        early, final = matched.loc[(reward, 5000)], matched.loc[(reward, 100000)]
        lines.append(f"| {reward} | {early.collision_rate:.2%} | {final.collision_rate:.2%} | {final.mean_speed_mps-early.mean_speed_mps:+.3f} |")
    lines += ["", "These use the same 50 development cases at both budgets. M2's 100k development "
              f"collision rate was {matched.loc[('M2',100000),'collision_rate']:.2%}, versus {values.loc['M2','collision_rate_mean']:.2%} on the reserved test; retain that sample/"
              "generalization difference rather than substituting development performance.", "",
              "## Behavioral checks and limitations", "",
              f"- Minimum-speed episodes (mean <20.5 m/s): {int(test.near_minimum_speed_episodes.sum())}/900; "
              f"all-SLOWER episodes: {int(test.all_slower_episodes.sum())}/900."]
    emergency = pd.read_csv(root / "diagnostics/emergency_by_checkpoint.csv")
    final = emergency[emergency.additional_steps == 100000]
    for label, sample in (("100k", final), ("5k", emergency[emergency.additional_steps == 5000]),
                          ("frozen", emergency[emergency.model == "Frozen"])):
        counts = [f"{reward} {int(rows.collision_after_one_second.sum())}/{len(rows)}"
                  for reward, rows in sample.groupby("model")]
        lines.append(f"- Emergency fixture failures ({label}): " + "; ".join(counts) + ".")
    actions = final.pivot(index=["model","train_seed"], columns="ego_x_m", values="action")
    crashes = final.pivot(index=["model","train_seed"], columns="ego_x_m", values="collision_after_one_second")
    lines.append(f"- Translating the relative fixture between ego x=150/500 changed actions in "
                 f"{int((actions[150]!=actions[500]).sum())}/{len(actions)} models and collision outcomes in "
                 f"{int((crashes[150]!=crashes[500]).sum())}/{len(crashes)}. These are narrow one-second "
                 "synthetic probes, not extra random-traffic crash-rate estimates.")
    audit_path = root / "diagnostics/reward_audit.csv"
    if audit_path.exists():
        sample = pd.read_csv(audit_path); sample = sample[sample.reward == "M2"]
        active = np.average(sample.thw_penalty_active_mean, weights=sample.decisions)
        cost = np.average(sample.potential_thw_penalty_mean, weights=sample.decisions)
        floor = np.average(sample.potential_m2_floor_mean, weights=sample.decisions)
        lines.append(f"- In the separate 15-episode M2 reward audit, THW penalties were active on "
                     f"{active:.2%} of decisions (mean cost {cost:.4f}); floor clipping occurred on "
                     f"{floor:.2%}. A disabled penalty or pervasive clipping did not explain that audit.")
    q_path = root / "diagnostics/value_estimate_audit.csv"
    if q_path.exists():
        q = pd.read_csv(q_path); final = q[q.model != "Frozen"]
        lines.append(f"- Synthetic Q estimates exceeded the current feasible return bound of 10 "
                     f"in {int(q.states_with_any_q_above_ten.min())}-{int(q.states_with_any_q_above_ten.max())} "
                     f"of {int(q.probe_states.max())} states per policy; final maxima ranged {final.maximum_q.min():.2f}-"
                     f"{final.maximum_q.max():.2f}, versus {q[q.model == 'Frozen'].maximum_q.iloc[0]:.2f} "
                     "for the frozen reference. These are value-estimation limits in sparse "
                     "constructed scenes, not measured rewards or confidence scores.")
    lines += ["", "TTC/THW exposure is the mean episode fraction among applicable post-action states, "
              "not all physics frames. Undefined values stay undefined; short collision episodes "
              "and full episodes receive equal weight. Longitudinal measures omit some lateral/rear risks.", "",
              "Three fine-tuning seeds from one source checkpoint and 100 shared cases support a "
              "bounded course-project finding. Statistical significance, universal superiority and "
              "robust emergency safety are not established. Weak headway incentives and "
              "representation limits remain hypotheses; no causal ablation isolated them.", "",
              "## Evidence and figures", "",
              "- [Detailed test comparison](figures/final_test_detail.pdf) and "
              "[development curves](figures/development_convergence_detail.pdf), with PNG copies alongside.",
              "- [Evaluation index](evaluation/index.json): raw episode CSVs, metadata and hashes.",
              "- [Convergence checks](evaluation/convergence_assessment.json), "
              "[emergency probes](diagnostics/emergency_by_checkpoint.csv) and "
              "[reward audit](diagnostics/reward_audit.csv).",
              "- [Integrity records](provenance/): original sources/configuration, completion and layout checks.", "",
              "No execution defect requiring a rerun was identified. Preserve this fixed-budget result; "
              "reward retuning or safety-response preservation belongs to a separately specified follow-up.", ""]
    (root / "report.md").write_text("\n".join(lines), encoding="utf-8")


def main():
    import time
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=Path("experiments/06_pretrained_finetuning_100k/configs/report.yaml"))
    args = parser.parse_args()
    config = load_config(args.config)
    root = Path(config["output_dir"]).resolve()
    while True:
        try:
            with exclusive_lock(root / "provenance" / "evaluation.lock"):
                review(config)
            break
        except RuntimeError as error:
            if "Another process holds" not in str(error):
                raise
            print("Waiting for the development checkpoint watcher to finish its cached evaluations.", flush=True)
            time.sleep(10)


if __name__ == "__main__":
    main()
