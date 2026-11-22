"""Five-step M0 diagnostic protocol; one setting changes per traffic pilot."""

import argparse
from copy import deepcopy
import json
from pathlib import Path

import numpy as np
import pandas as pd
from stable_baselines3 import PPO
import torch
import yaml

from highway_env.vehicle.behavior import IDMVehicle
from highway_rl.config import load_config, timestamp
from highway_rl.environment import make_env
from highway_rl.evaluate import evaluate_model
from highway_rl.train import train_model


def model_for(config, seed):
    for path in sorted((Path(config["output_dir"]) / "models").glob(f"M0_seed{seed}_*.zip"), reverse=True):
        if not path.with_suffix(".json").exists():
            continue
        meta = json.loads(path.with_suffix(".json").read_text())
        target = config["training"]
        if (meta["actual_steps"] == 30720 and meta["train_seed"] == seed
                and all(meta["config"].get(k) == config.get(k) for k in ("environment", "rewards"))
                and all(meta["ppo"].get(k, default) == target[k]
                        for k, default in (("n_steps", 2048), ("gamma", 0.99), ("ent_coef", 0.0)))):
            print(f"Reusing {path}", flush=True)
            return path.resolve()
    return train_model(config, "M0", seed=seed, steps=30720)


def evaluation_for(model, config, episodes, start):
    root = Path(config["output_dir"]) / "evaluation"
    for path in sorted(root.glob(model.stem + "_eval_*.csv"), reverse=True):
        if path.with_suffix(".json").exists():
            meta = json.loads(path.with_suffix(".json").read_text())
            if (meta["episodes"] == episodes and meta["seed_start"] == start
                    and all(meta["evaluation"][k] == config["evaluation"][k]
                            for k in ("ttc_threshold_s", "thw_threshold_s"))):
                print(f"Reusing {path}", flush=True)
                return path.resolve()
    return evaluate_model(model, config, episodes=episodes, seed_start=start)


def probes(model_path, config, destination):
    """Read native observations from fixed physical states; never step them."""
    if destination.exists():
        data = pd.read_csv(destination)
        if (len(data) == 18 and (data.model_id == model_path.stem).all()
                and "ego_x_m" in data and (data.ego_x_m == 500).all()):
            return destination
    model = PPO.load(model_path, device="cpu")
    env = make_env(config)
    rows = []
    try:
        env.reset(seed=0)
        native, ego = env.unwrapped, env.unwrapped.vehicle
        for speed in (20, 25, 30):
            for scene, gap, lead_speed, blocked in (
                ("free", 100, 25, True), ("clear_open", 100, 25, False),
                ("lead_30", 30, 20, True),
                ("lead_15", 15, 20, True), ("lead_5", 5, 20, True),
                ("lead_5_open", 5, 20, False),
            ):
                # The native observer keeps absolute ego x and clips it at
                # 200 m. Most trained episode states are in that clipped range.
                ego.position = np.array([500.0, 4.0])
                ego.heading, ego.speed = 0.0, float(speed)
                ego.on_state_update()
                ego.target_lane_index, ego.target_speed = ego.lane_index, float(speed)
                ego.speed_index = int(np.argmin(abs(ego.target_speeds - speed)))
                lead = IDMVehicle(native.road, [500 + gap + ego.LENGTH, 4], 0, lead_speed)
                native.road.vehicles = [ego, lead]
                if blocked:
                    native.road.vehicles.extend(IDMVehicle(native.road, [500, y], 0, 25) for y in (0, 8))
                observation = native.observation_type.observe()
                tensor, _ = model.policy.obs_to_tensor(observation)
                with torch.no_grad():
                    probabilities = model.policy.get_distribution(tensor).distribution.probs.cpu().numpy()[0]
                rows.append(dict(model_id=model_path.stem, ego_x_m=500, ego_speed_mps=speed,
                                 scene=scene, clearance_m=gap, leader_speed_mps=lead_speed,
                                 action=int(np.argmax(probabilities)),
                                 **{f"p_action{i}": float(p) for i, p in enumerate(probabilities)}))
    finally:
        env.close()
    destination.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(destination, index=False)
    return destination


def responds(probe_path):
    data = pd.read_csv(probe_path)
    # A close leader at 20 m/s with both adjacent lanes occupied calls for
    # deceleration from 25/30 m/s. This fixture is feasible with target 20.
    return any(any(int(data[(data.ego_speed_mps == speed) & (data.scene == scene)].action.iloc[0]) != 4
                   for scene in ("free", "clear_open"))
               and int(data[(data.ego_speed_mps == speed) & (data.scene == "lead_5")].action.iloc[0]) == 4
               for speed in (25, 30))


def metrics(csv_path):
    data = pd.read_csv(csv_path)
    return dict(collisions=int(data.collision.sum()), episodes=len(data),
                collision_rate=float(data.collision.mean()), speed=float(data.mean_speed_mps.mean()),
                low_thw=float(data.low_thw_exposure.mean()),
                lane_changes=float(data.lane_changes.mean()),
                slower_fraction=float(data.slower_actions.sum() / data.steps.sum()),
                faster_fraction=float(data.faster_actions.sum() / data.steps.sum()))


def promising(value, control):
    return value["speed"] > control["speed"] + 0.5 and value["collisions"] <= control["collisions"]


def plot_screening(summary_path):
    """Display the traffic screen separately from the empty-road diagnostic."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    frame = pd.read_csv(summary_path)
    names = ("control", "rollout512", "gamma095", "entropy001")
    rows = frame.set_index("run").loc[[f"{name}_seed0_eval20000" for name in names]]
    labels = ("Control", "Rollout 512", "Gamma 0.95", "Entropy 0.01")
    fig, axes = plt.subplots(1, 2, figsize=(10, 4), layout="constrained")
    for ax, column, title in zip(axes, ("speed", "collision_rate"),
                                  ("Mean episode speed (m/s)", "Collision rate")):
        bars = ax.bar(labels, rows[column], color=["#777777", "#4C78A8", "#F58518", "#54A24B"])
        values = [f"{v:.3f}" for v in rows[column]] if column == "speed" else [f"{v:.0%}" for v in rows[column]]
        ax.bar_label(bars, labels=values, padding=3)
        ax.set(ylabel=title, ylim=(0, 32 if column == "speed" else 1))
        ax.tick_params(axis="x", labelrotation=20)
        ax.grid(axis="y", alpha=0.25)
        ax.set_axisbelow(True)
    fig.suptitle("M0 traffic pilots: training seed 0, 20 shared development episodes")
    destination = Path(summary_path).parent / "figures" / "pilot_screening.png"
    destination.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(destination, dpi=180)
    plt.close(fig)
    return destination


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=Path("experiments/03_behavior_pilots/results"))
    args = parser.parse_args()
    root = args.output_dir
    root.mkdir(parents=True, exist_ok=True)
    project = Path(__file__).resolve().parents[3]
    base = load_config(project / "experiments/03_behavior_pilots/configs/behavior_pilots.yaml")
    old = json.loads((project / "experiments/02_fast_ppo/results/study.json").read_text())
    state = dict(started_utc=timestamp(), steps=30720,
                 screening_seeds=[20000, 20019], confirmation_seeds=[21000, 21019],
                 holdout_seeds=[30000, 30049], runs={}, selected=None,
                 candidate_changes={"rollout512": {"n_steps": 512},
                                    "gamma095": {"gamma": 0.95},
                                    "entropy001": {"ent_coef": 0.01}},
                 screening_rule="Mean speed > control + 0.5 m/s and no additional development collisions",
                 probe_rule="At ego speed 25 or 30, choose SLOWER for the close blocked-lane leader and a different action in at least one free-flow scene")

    def record(stage):
        state.update(stage=stage, updated_utc=timestamp())
        temporary = root / "study.tmp.json"
        temporary.write_text(json.dumps(state, indent=2) + "\n", encoding="utf-8")
        temporary.replace(root / "study.json")
        print(f"BEHAVIOR STAGE: {stage}", flush=True)

    def configuration(name):
        config = deepcopy(base)
        config["output_dir"] = (root / name).as_posix()
        if name == "empty_road":
            config["environment"]["vehicles_count"] = 0
        elif name == "rollout512":
            config["training"]["n_steps"] = 512
        elif name == "gamma095":
            config["training"]["gamma"] = 0.95
        elif name == "entropy001":
            config["training"]["ent_coef"] = 0.01
        return config

    def evaluate(name, seed, count, start, model=None):
        config = configuration(name)
        record(f"training {name} seed {seed}" if model is None else f"loading {name} seed {seed}")
        model = model_for(config, seed) if model is None else Path(model).resolve()
        record(f"evaluating {name} seed {seed} episodes {start}-{start + count - 1}")
        csv_path = evaluation_for(model, config, count, start)
        probe_path = probes(model, config, root / "probes" / f"{name}_seed{seed}.csv")
        value = metrics(csv_path)
        key = f"{name}_seed{seed}_eval{start}"
        state["runs"][key] = dict(model=str(model), evaluation=str(csv_path),
                                  probes=str(probe_path), responsive_probe=responds(probe_path), **value)
        record(f"completed {key}")
        return model, value, responds(probe_path)

    evaluate("empty_road", 0, 10, 20000)
    _, control, _ = evaluate("control", 0, 20, 20000, old["models"]["M0_seed0"])
    candidates = []
    for name in ("rollout512", "gamma095", "entropy001"):
        _, value, _ = evaluate(name, 0, 20, 20000)
        if promising(value, control):
            candidates.append(name)
    state["screened_candidates"] = candidates
    record("screening complete")
    eligible = []
    if candidates:
        _, control1, _ = evaluate("control", 1, 20, 21000, old["models"]["M0_seed1"])
        for name in candidates:
            _, value, response1 = evaluate(name, 1, 20, 21000)
            response0 = state["runs"][f"{name}_seed0_eval20000"]["responsive_probe"]
            if promising(value, control1) and response0 and response1:
                eligible.append((value["collisions"], -value["speed"], value["low_thw"], name))
    state["confirmed_candidates"] = [entry[-1] for entry in sorted(eligible)]
    if eligible:
        name = min(eligible)[-1]
        state["selected"] = name
        selected = configuration(name)
        selected["evaluation"].update(episodes=50, seed_start=30000)
        (project / "experiments/03_behavior_pilots/configs/traffic_aware.yaml").write_text(yaml.safe_dump(selected, sort_keys=False), encoding="utf-8")
        (root / "frozen_config.yaml").write_text(yaml.safe_dump(selected, sort_keys=False), encoding="utf-8")
        record("configuration frozen before holdout")
        for seed in (0, 1):
            key = f"{name}_seed{seed}_eval{20000 if seed == 0 else 21000}"
            evaluate(name, seed, 50, 30000, state["runs"][key]["model"])
            evaluate("control", seed, 50, 30000, old["models"][f"M0_seed{seed}"])
    rows = [dict(run=key, **value) for key, value in state["runs"].items()]
    pd.DataFrame(rows).to_csv(root / "summary.csv", index=False)
    plot_screening(root / "summary.csv")
    record("complete")


if __name__ == "__main__":
    torch.set_num_threads(1)
    main()
