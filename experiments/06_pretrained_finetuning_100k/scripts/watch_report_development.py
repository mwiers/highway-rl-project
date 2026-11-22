"""Evaluate completed development checkpoints while independent models train.

Never accesses reserved test scenarios. The final review reuses hash-verified
evaluation records and waits for this process's exclusive evaluation lock.
"""

import json
from pathlib import Path
import time

import torch

from highway_rl.config import load_config, timestamp
from run_report_study import exclusive_lock, write_json
from review_report_study import cached_evaluation


def main():
    torch.set_num_threads(1)
    config = load_config("experiments/06_pretrained_finetuning_100k/configs/report.yaml")
    root = Path(config["output_dir"]).resolve()
    # Use the already frozen copy, not an editable configuration.
    config = load_config(root / "provenance" / "config.yaml")
    with exclusive_lock(root / "provenance" / "evaluation.lock"):
        output = root / "evaluation"
        output.mkdir(exist_ok=True)
        index_path = output / "index.json"
        index = json.loads(index_path.read_text()) if index_path.exists() else {}

        def progress(key, count):
            write_json(output / "watch_status.json", dict(stage="development_only", current=key,
                                                         evaluations_completed=count, updated_utc=timestamp()))

        frozen = Path(config["study"]["frozen_model"])
        cached_evaluation(config, root, frozen, "Frozen", -1, 0, "development", index, progress)
        expected = 1 + 3 * len(config["study"]["training_seeds"]) * len(config["training"]["checkpoint_steps"])
        while len(index) < expected:
            candidates = list((root / "models").glob("*.json")) + list((root / "models" / "checkpoints").glob("*/*.json"))
            ordered = []
            for sidecar in candidates:
                meta = json.loads(sidecar.read_text())
                step, reward, seed = meta["actual_steps"], meta["reward"], meta["train_seed"]
                key = f"development/{reward}_seed{seed}/step{step}"
                if step not in config["training"]["checkpoint_steps"] or key in index:
                    continue
                ordered.append((step, reward, seed, sidecar.with_suffix(".zip")))
            if not ordered:
                time.sleep(15)
                continue
            for step, reward, seed, path in sorted(ordered):
                cached_evaluation(config, root, path, reward, seed, step, "development", index, progress)
        write_json(output / "watch_status.json", dict(stage="complete", evaluations_completed=len(index),
                                                     updated_utc=timestamp(), reserved_test_scenarios_accessed=False))
        print("All development checkpoints evaluated; reserved test scenarios remain untouched.", flush=True)


if __name__ == "__main__":
    main()
