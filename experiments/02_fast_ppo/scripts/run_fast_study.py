"""Run the authorized baseline pilot and sequential three-seed fast study.

Completed models/evaluations in the output directory are reused on restart.
This is a fixed course-project protocol, not a hyperparameter search.
"""

import argparse
from copy import deepcopy
import json
from pathlib import Path

import pandas as pd
import yaml

from highway_rl.config import load_config, timestamp
from highway_rl.evaluate import evaluate_model
from highway_rl.plots import compare_results
from highway_rl.train import train_model


def existing_model(config, reward, seed):
    root = Path(config["output_dir"])
    for path in sorted((root / "models").glob(f"{reward}_seed{seed}_*.zip"), reverse=True):
        if not path.with_suffix(".json").exists():
            continue
        metadata = json.loads(path.with_suffix(".json").read_text())
        if (metadata["requested_steps"] == 30000
                and metadata["actual_steps"] == 30720
                and metadata.get("environment_id") == "highway-fast-v0"
                and all(metadata["config"].get(key) == config.get(key)
                        for key in ("environment", "rewards"))
                and metadata["ppo"]["n_steps"] == 2048):
            print(f"Reusing completed model {path}", flush=True)
            return path
    return train_model(config, reward, seed=seed, steps=30000)


def existing_evaluation(model, config, episodes, seed_start):
    root = Path(config["output_dir"]) / "evaluation"
    for path in sorted(root.glob(f"{model.stem}_eval_*.csv"), reverse=True):
        if not path.with_suffix(".json").exists():
            continue
        metadata = json.loads(path.with_suffix(".json").read_text())
        if (metadata["episodes"] == episodes and metadata["seed_start"] == seed_start
                and metadata["evaluation"]["ttc_threshold_s"] == config["evaluation"]["ttc_threshold_s"]
                and metadata["evaluation"]["thw_threshold_s"] == config["evaluation"]["thw_threshold_s"]):
            print(f"Reusing completed evaluation {path}", flush=True)
            return path
    return evaluate_model(model, config, episodes=episodes, seed_start=seed_start)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=Path("experiments/02_fast_ppo/results"))
    args = parser.parse_args()
    root = args.output_dir.resolve()
    root.mkdir(parents=True, exist_ok=True)
    config_path = Path(__file__).resolve().parents[1] / "configs" / "fast.yaml"
    base = load_config(config_path)
    base["training"] = {"steps": 30000, "seed": 0}
    base["evaluation"].update(episodes=50, seed_start=10000)
    state = {
        "started_utc": timestamp(), "training_seeds": [0, 1, 2],
        "requested_steps_per_model": 30000, "rollout_steps": 2048,
        "actual_steps_per_model": 30720,
        "pilot_episode_seeds": [20000, 20019],
        "final_episode_seeds": [10000, 10049],
        "selection_rule": "Use speed weight 0.8 only if the default M0 pilot mean episode speed is <=20.5 m/s; otherwise retain 0.4. Freeze before M1/M2 or final evaluation.",
        "methodology_changes": {
            "environment": ["highway-v0", "highway-fast-v0"],
            "lanes": [4, 3], "surrounding_vehicles": [50, 20],
            "simulation_frequency_hz": [15, 5], "duration_s": [40, 30],
            "ego_spacing": [2, 1.5],
            "background_collision_checks": [True, False],
            "lateral_observation_range_m": [[-16, 16], [-12, 12]],
            "training_steps_requested": [10000, 30000],
            "training_seeds": [[0], [0, 1, 2]],
            "evaluation_episodes_per_model": [20, 50],
        },
        "models": {}, "evaluations": {}, "pilots": {},
    }

    def record(stage):
        state["stage"] = stage
        state["updated_utc"] = timestamp()
        temporary = root / "study.tmp.json"
        temporary.write_text(json.dumps(state, indent=2) + "\n", encoding="utf-8")
        temporary.replace(root / "study.json")
        print(f"STUDY STAGE: {stage}", flush=True)

    def candidate(weight, folder):
        config = deepcopy(base)
        config["environment"] = {"id": "highway-fast-v0", "high_speed_reward": weight}
        output = root / folder
        project = Path(__file__).resolve().parents[3]
        config["output_dir"] = str(output.relative_to(project) if output.is_relative_to(project) else output)
        return config

    default = candidate(0.4, "default")
    record("default M0 pilot")
    model = existing_model(default, "M0", 0)
    evaluation = existing_evaluation(model, default, 20, 20000)
    pilot = pd.read_csv(evaluation)
    pilot_mean = float(pilot.mean_speed_mps.mean())
    state["pilots"]["default"] = {"model": str(model), "evaluation": str(evaluation),
                                    "mean_speed_mps": pilot_mean}
    selected = default
    if pilot_mean <= 20.5:
        selected = candidate(0.8, "speed08")
        record("stronger speed reward M0 pilot")
        model = existing_model(selected, "M0", 0)
        evaluation = existing_evaluation(model, selected, 20, 20000)
        pilot = pd.read_csv(evaluation)
        state["pilots"]["speed08"] = {"model": str(model), "evaluation": str(evaluation),
                                       "mean_speed_mps": float(pilot.mean_speed_mps.mean())}
    state["selected_high_speed_reward"] = selected["environment"]["high_speed_reward"]
    state["methodology_changes"]["high_speed_reward"] = [0.4, state["selected_high_speed_reward"]]
    state["selected_output_dir"] = selected["output_dir"]
    # Persist the chosen configuration for ordinary train/evaluate/plot CLIs.
    config_path.write_text(yaml.safe_dump(selected, sort_keys=False), encoding="utf-8")
    (root / "selected_config.yaml").write_text(yaml.safe_dump(selected, sort_keys=False), encoding="utf-8")
    record("configuration frozen")

    for seed in (0, 1, 2):
        csv_paths = []
        for reward in ("M0", "M1", "M2"):
            key = f"{reward}_seed{seed}"
            record(f"training {key}")
            model = existing_model(selected, reward, seed)
            state["models"][key] = str(model)
            record(f"evaluating {key}")
            evaluation = existing_evaluation(model, selected, 50, 10000)
            state["evaluations"][key] = str(evaluation)
            csv_paths.append(evaluation)
            record(f"completed {key}")
        compare_results(selected, seed=seed, csv_paths=csv_paths)
    record("aggregating three training seeds")
    state["summary_csv"] = str(compare_results(selected, csv_paths=list(state["evaluations"].values())))
    record("complete")


if __name__ == "__main__":
    main()
