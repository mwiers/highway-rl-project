"""Evaluate the frozen 100k study, assess development stability, and report test results."""

import argparse
from datetime import datetime
from contextlib import redirect_stdout
from copy import deepcopy
import hashlib
import json
from pathlib import Path
from zipfile import ZipFile, ZIP_DEFLATED

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from stable_baselines3 import DQN
import torch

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
        pilots = sorted(Path("results/pretrained_finetuning_5k/models").glob(f"{key}_*.json"))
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
    analysis_sources = [Path(__file__), Path("scripts/watch_report_development.py"), Path("scripts/audit_pretrained.py"),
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
    """Generate a factual result report; avoid claiming convergence from budget alone."""
    def fmt(value, style):
        return format(value, style) if value is not None and np.isfinite(value) else "undefined"

    rows = ["| Reward | Collisions / 300 model-episodes | Mean collision rate ± seed SD | Mean speed (m/s) | Low-TTC exposure | Low-THW exposure |",
            "|---|---:|---:|---:|---:|---:|"]
    for _, row in aggregate_data.iterrows():
        rows.append(f"| {row.reward} | {int(row.collisions)}/300 | {row.collision_rate_mean:.2%} ± {100*row.collision_rate_std:.2f} pp | {row.mean_speed_mps_mean:.3f} | {fmt(row.low_ttc_exposure_mean, '.2%')} | {fmt(row.low_thw_exposure_mean, '.2%')} |")
    individual = ["| Reward | Training seed | Collisions / 100 | Speed (m/s) |", "|---|---:|---:|---:|"]
    for _, row in test.sort_values(["reward", "train_seed"]).iterrows():
        individual.append(f"| {row.reward} | {int(row.train_seed)} | {int(row.collisions)}/100 | {row.mean_speed_mps:.3f} |")
    body = "# Final 100,000-step pretrained DQN report experiment\n\n"
    body += "All nine models completed the fixed additional budget. Each has 99,900 new gradient updates, shared initial online/target weights and fresh replay/optimizer state. The source's 460,000 pretraining steps are separate.\n\n"
    body += "The common task was HighwayEnv 1.12.1 highway-fast-v0: three lanes, 20 surrounding vehicles, 5 Hz simulation, 1 Hz decisions, 30-second episodes, native (5, 5) kinematic observations and five discrete actions. The native high-speed reward weight was 0.4. M0 retained the native reward; M1 subtracted a bounded linear TTC penalty (weight 0.25, threshold 2 s); M2 also subtracted a THW penalty (weight 0.10, threshold 3 s). Shaped rewards were floored at zero. Reward choice was the only experimental difference within a training seed.\n\n"
    body += "Fine-tuning used the source DQN's two 256-unit ReLU layers, gamma 0.9, batch size 64, replay capacity 100,000, one update per environment step after 100 warmup steps, and target updates every 1,000 steps. Learning rate was 0.0001; epsilon decayed from 0.10 to 0.03 over the first 1,000 steps. Independent CPU processes used one Torch thread each, with up to nine running concurrently as authorized. This is a DQN fine-tuning experiment, distinct from the earlier PPO pilots.\n\n"
    execution = json.loads((root / "study.json").read_text())
    start = datetime.strptime(execution["started_utc"], "%Y%m%dT%H%M%S%fZ")
    finished = datetime.strptime(execution["training_complete_utc"], "%Y%m%dT%H%M%S%fZ")
    body += f"Elapsed study training wall time: {(finished-start).total_seconds()/3600:.2f} hours. Individual model wall times summed: {sum(m['elapsed_s'] for m in metadata.values())/3600:.2f} hours; this sum includes concurrent intervals and is not serial elapsed time or CPU time. The worker execution history is recorded in study.json.\n\n"
    body += "A transient Windows status-file lock interrupted the supervisor. It reattached the same continuing training processes and added a status-write retry; no model was restarted and no learning settings changed. Execution amendments and the original source archive are retained in the provenance records.\n\n"
    body += "## Primary reserved-test comparison\n\n" + "\n".join(rows) + "\n\n"
    body += f"Frozen reference, evaluated once: {frozen['collisions']}/100 collisions, mean speed {frozen['mean_speed_mps']:.3f} m/s, low-TTC exposure {fmt(frozen['low_ttc_exposure'], '.2%')}, low-THW exposure {fmt(frozen['low_thw_exposure'], '.2%')}.\n\n"
    body += "The same 100 traffic scenarios (seeds 50000–50099) are reused by the three fine-tuned policies per reward. These are 300 model-episodes, not 300 independent traffic scenarios. Error bars/SD describe three fine-tuning seeds, not confidence bounds. The publisher's original training/evaluation scenarios are unknown. No checkpoint was selected from test results.\n\n"
    body += "\n".join(individual) + "\n\n"
    values = aggregate_data.set_index("reward")
    control = values.loc["M0"]
    for reward in ("M1", "M2"):
        value = values.loc[reward]
        paired_rates = test[test.reward == reward].set_index("train_seed").collision_rate - test[test.reward == "M0"].set_index("train_seed").collision_rate
        body += f"{reward} versus equally trained M0: collision-rate change {100*(value.collision_rate_mean-control.collision_rate_mean):+.2f} pp; speed change {100*(value.mean_speed_mps_mean/control.mean_speed_mps_mean-1):+.2f}%; low-TTC change {100*(value.low_ttc_exposure_mean-control.low_ttc_exposure_mean):+.2f} pp; low-THW change {100*(value.low_thw_exposure_mean-control.low_thw_exposure_mean):+.2f} pp. Fewer collisions in {int((paired_rates < 0).sum())}/3 training seeds; ties in {int((paired_rates == 0).sum())}/3.\n\n"
    body += "## Development convergence assessment\n\n"
    for reward, result in stability.items():
        r = result["aggregate_ranges"]
        def pp(value):
            return fmt(None if value is None else 100 * value, ".2f")
        body += f"- **{reward}: {result['assessment']}.** Aggregate 50k–100k ranges: collision {pp(r['collision_rate'])} pp; speed {fmt(r['mean_speed_mps'], '.3f')} m/s; low-TTC {pp(r['low_ttc_exposure'])} pp; low-THW {pp(r['low_thw_exposure'])} pp.\n"
    body += "\nThe frozen protocol defines descriptive engineering tolerances (4 pp collisions, 0.5 m/s speed, 3 pp TTC/THW exposure) over the last three checkpoints. Aggregate and per-seed checks are reported separately in evaluation/convergence_assessment.json. These checks do not prove statistical convergence or optimality. Continued improvement, regression or oscillation must be acknowledged; 100,000 steps alone does not establish convergence.\n\n"
    body += "A plateau in the selected metrics is not a safety certificate. Emergency regressions and action collapse must be considered separately. The pilot-prefix comparison in diagnostics/ checks whether the first 5,000 steps reproduce the earlier pilot tensors under the fixed absolute exploration schedule.\n\n"
    development = pd.read_csv(root / "evaluation" / "development_by_model.csv")
    matched = development.groupby(["reward", "additional_steps"])[METRICS].mean()
    body += "### Effect of the longer budget on matched development scenarios\n\n"
    body += "These comparisons reuse the same 50 development cases at both budgets; they do not compare the pilot's development sample with the reserved test sample.\n\n"
    body += "| Reward | 5k collision rate | 100k collision rate | Collision change (pp) | Speed change (m/s) | Low-TTC change (pp) | Low-THW change (pp) |\n|---|---:|---:|---:|---:|---:|---:|\n"
    for reward in ("M0", "M1", "M2"):
        early, final = matched.loc[(reward, 5000)], matched.loc[(reward, 100000)]
        body += f"| {reward} | {early.collision_rate:.2%} | {final.collision_rate:.2%} | {100*(final.collision_rate-early.collision_rate):+.2f} | {final.mean_speed_mps-early.mean_speed_mps:+.3f} | {100*(final.low_ttc_exposure-early.low_ttc_exposure):+.2f} | {100*(final.low_thw_exposure-early.low_thw_exposure):+.2f} |\n"
    body += "\n"
    body += "## Behavioral and interpretation checks\n\n"
    body += f"Near-minimum-speed episodes (mean <20.5 m/s) across the 900 final model-episodes: {int(test.near_minimum_speed_episodes.sum())}. Action fractions are in evaluation/test_by_model.csv. Emergency probe outcomes at every checkpoint are in diagnostics/emergency_by_checkpoint.csv. They are synthetic checks separate from the random-traffic test sample.\n\n"
    body += f"Episodes choosing SLOWER on every decision: {int(test.all_slower_episodes.sum())}/900; choosing FASTER on every decision: {int(test.all_faster_episodes.sum())}/900. These are diagnostic action counts, not additional independent evaluations.\n\n"
    emergency = pd.read_csv(root / "diagnostics" / "emergency_by_checkpoint.csv")
    body += "Controlled emergency collisions at the final budget (two ego positions per training seed, six checks per reward): "
    body += "; ".join(f"{reward} {int(group.collision_after_one_second.sum())}/6" for reward, group in emergency[emergency.additional_steps == 100000].groupby("model")) + ". The frozen reference is checked at the same two positions. These fixtures test only the first one-second response and are not a general crash-rate estimate.\n\n"
    body += "TTC/THW exposures use applicable post-action states at 1 Hz with thresholds 1.5 s and 3 s. Missing measurements are not zero. Episode means weight shortened collision episodes equally with complete episodes. The shared physical-state measurements cover longitudinal interactions in occupied lanes, not all lateral/rear risks. Training reward levels cannot be compared directly across reward definitions.\n\n"
    body += "The native fast task disables NPC–NPC collision checking while retaining ego collision checking. The ego's discrete target speeds are 20, 25 and 30 m/s; the SLOWER action cannot request a target below 20 m/s. These common task choices and the limited observation should be acknowledged when interpreting safety. Actual defaults are recorded in provenance/observed_environment.json. Results concern this simulator and shared pretrained checkpoint, not real-road validation.\n\n"
    body += "Possible reasons for limited improvement include incomplete adaptation to the new reward, competing speed/headway incentives, limited observation/representation, and instability of continued training. These remain hypotheses unless isolated by an ablation. The final reward audit records whether penalties were active; the emergency checks help distinguish aggregate gains from lost safety responses. No architecture or reward weights changed during this study.\n\n"
    body += "## Reproducibility and artifacts\n\nThe frozen protocol is in protocol.json and provenance/config.yaml; training and analysis sources are archived in provenance/. Models/checkpoints, final replay buffers and hashes are retained. Raw evaluation CSVs and their metadata are indexed in evaluation/index.json. Primary figures are figures/final_test_comparison.png/.pdf and development curves are figures/development_convergence.png/.pdf. Paired collision changes are in evaluation/paired_test_comparisons.csv. Earlier pilot data remain in their separate experiment directory.\n"
    (root / "report.md").write_text(body, encoding="utf-8")


def main():
    import time
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=Path("configs/report.yaml"))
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
