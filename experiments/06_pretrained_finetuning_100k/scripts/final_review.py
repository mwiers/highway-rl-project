"""Post-hoc review of saved results only; never trains or evaluates a policy."""
from pathlib import Path
from datetime import datetime, timezone
import hashlib
import json
import time

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter, FuncFormatter, MultipleLocator
import numpy as np
import pandas as pd

root = Path(__file__).resolve().parents[1] / "results"
test = pd.read_csv(root / "evaluation/test_by_model.csv")
development = pd.read_csv(root / "evaluation/development_by_model.csv")
reference = pd.read_csv(root / "evaluation/frozen_reference.csv").set_index("split")
colors = {"M0": "#4C78A8", "M1": "#F58518", "M2": "#54A24B"}
metrics = ["collision_rate", "mean_speed_mps", "low_ttc_exposure", "low_thw_exposure"]
titles = ["Collision rate", "Mean episode speed (m/s)", "Low-TTC exposure (<1.5 s)", "Low-THW exposure (<3 s)"]
for split, frame, filename in [("test", test, "final_test_detail"), ("development", development, "development_convergence_detail")]:
    fig, axes = plt.subplots(2, 2, figsize=(10, 7.5), layout="constrained")
    for ax, metric, title in zip(axes.flat, metrics, titles):
        for i, (reward, rows) in enumerate(frame.groupby("reward")):
            if split == "test":
                ax.errorbar(i, rows[metric].mean(), yerr=rows[metric].std(), marker="o", color=colors[reward], capsize=5, markersize=9)
                ax.scatter(i + np.linspace(-0.08, 0.08, 3), rows[metric], color="black", s=18, zorder=3)
                ax.set(xticks=range(3), xticklabels=list(colors), xlim=(-0.5, 2.5))
            else:
                for _, sample in rows.groupby("train_seed"):
                    sample = sample.sort_values("additional_steps")
                    ax.plot(sample.additional_steps, sample[metric], color=colors[reward], alpha=0.22, linewidth=1)
                values = rows.groupby("additional_steps")[metric].agg(["mean", "std"])
                ax.errorbar(values.index, values["mean"], yerr=values["std"], marker="o", capsize=3, color=colors[reward], label=reward)
                ax.set(xlabel="Additional training steps", xticks=[5000, 25000, 50000, 75000, 100000])
                ax.xaxis.set_major_formatter(FuncFormatter(lambda x, _: f"{x/1000:g}k"))
        frozen = float(reference.loc[split, metric])
        ax.axhline(frozen, color="#777777", linestyle="--", label="Frozen reference")
        ax.set_title(title)
        if metric != "mean_speed_mps":
            ax.yaxis.set_major_formatter(PercentFormatter(1, decimals=0))
            ax.yaxis.set_major_locator(MultipleLocator(0.02 if metric == "low_thw_exposure" else 0.05))
            ax.set_ylim((0.90, 1.0) if metric == "low_thw_exposure" else (0, 0.30 if split == "development" else 0.20))
        elif split == "test":
            ax.set_ylim(28.2, 29.1)
        ax.grid(alpha=0.2)
    axes[0, 0].legend(fontsize=8)
    cases = 100 if split == "test" else 50
    fig.suptitle(f"{'Reserved test, final 100k models' if split == 'test' else 'Development across training budgets'}: 3 seeds, {cases} shared scenarios\nSample SD across seeds; detailed axes; exposures conditional on applicability", fontsize=11)
    for suffix in ("png", "pdf"):
        fig.savefig(root / "figures" / f"{filename}.{suffix}", dpi=200)
    plt.close(fig)

state_path = root / "study.json"
state = json.loads(state_path.read_text())
assert state["stage"] == "complete"
state["final_review"] = dict(completed_utc=datetime.now(timezone.utc).isoformat(), script=str(Path(__file__).resolve()), script_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(), report_sha256=hashlib.sha256((root / "report.md").read_bytes()).hexdigest(), value_audit=str(root / "diagnostics/value_estimate_audit.csv"), primary_results_unchanged=True)
temporary = state_path.with_suffix(".review.tmp")
for attempt in range(40):
    try:
        temporary.write_text(json.dumps(state, indent=2) + "\n")
        temporary.replace(state_path)
        break
    except PermissionError:
        if attempt == 39:
            raise
        time.sleep(0.25)
print("Detailed figures updated from saved results; no policies evaluated.")
