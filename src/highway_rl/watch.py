"""Watch saved agents in their recorded task, or export animated GIFs."""

import argparse
from copy import copy, deepcopy
import hashlib
import json
import math
from pathlib import Path

import gymnasium as gym
import highway_env  # noqa: F401 -- environment registration
from highway_env.envs.common.graphics import EnvViewer
import numpy as np
from PIL import Image, ImageDraw, ImageFont
import pygame
from stable_baselines3 import DQN, PPO
import torch

from .config import REWARDS, load_config, positive_int, seed_value, selected_rewards, timestamp
from .evaluate import latest_models
from .rewards import SafetyReward

REPORT_CONFIG = Path(__file__).resolve().parents[2] / "experiments/06_pretrained_finetuning_100k/configs/report.yaml"
ACTIONS = ("LEFT", "IDLE", "RIGHT", "FASTER", "SLOWER")


class PlaybackStopped(Exception):
    """Close playback without treating the window's close button as a crash."""


def playback_speed(value):
    number = float(value)
    if not math.isfinite(number) or number <= 0:
        raise argparse.ArgumentTypeError("speed must be finite and greater than zero")
    return number


def gif_frame_durations(count, fps, speed):
    """Distribute GIF's 10 ms ticks so 30/60 FPS exports keep the right speed."""
    if fps * speed > 100:
        raise ValueError("GIF export supports at most 100 frames/second; reduce --fps or --speed")
    boundaries = [10 * round(i * 100 / (fps * speed)) for i in range(count + 1)]
    return [b - a for a, b in zip(boundaries, boundaries[1:])]


class PlaybackViewer(EnvViewer):
    """Display controls never forward keyboard commands to the ego vehicle."""

    def __init__(self, env, *, live, speed, label, fps):
        super().__init__(env)
        self.live, self.speed, self.label = live, speed, label
        self.scenario = None
        self.action = "START"
        self.paused = False
        self.frames = []
        self.fps = fps
        self.previous = None
        self.font = ImageFont.load_default(size=16)
        # SDL's dummy driver still supports off-screen drawing for GIF export.
        if self.offscreen:
            self.enabled = True

    def _draw_frame(self, seconds):
        super().display()
        status = (f"{self.label} | traffic seed {self.scenario} | {seconds:.1f} s | "
                  f"{self.env.vehicle.speed:.1f} m/s | {self.action}")
        if self.live:
            pygame.display.set_caption(status + " | Space: pause | Esc: quit")
            self.clock.tick(self.fps * self.speed)
            self.handle_events()
        else:
            pixels = Image.fromarray(self.get_image())
            frame = Image.new("RGB", (pixels.width, pixels.height + 32), "#182230")
            frame.paste(pixels, (0, 32))
            ImageDraw.Draw(frame).text((8, 6), status, font=self.font, fill="white")
            self.frames.append(frame)

    def display(self):
        """Interpolate copies for drawing; never change live simulation objects."""
        native = self.env
        current = dict(steps=native.steps, vehicles={
            id(v): (v.position.copy(), float(v.heading), float(v.speed), bool(v.crashed))
            for v in native.road.vehicles})
        frequency = native.config["simulation_frequency"]
        previous = self.previous
        if previous is None or native.steps <= previous["steps"]:
            self._draw_frame(native.steps / frequency)
        else:
            count = (native.steps - previous["steps"]) * self.fps // frequency
            for i in range(1, count + 1):
                fraction = i / count
                scene = copy(native)
                scene.road = copy(native.road)
                vehicles = {}
                for vehicle in native.road.vehicles:
                    end = current["vehicles"][id(vehicle)]
                    start = previous["vehicles"].get(id(vehicle), end)
                    drawn = copy(vehicle)
                    drawn.position = start[0] + fraction * (end[0] - start[0])
                    angle = (end[1] - start[1] + np.pi) % (2 * np.pi) - np.pi
                    drawn.heading = start[1] + fraction * angle
                    drawn.speed = start[2] + fraction * (end[2] - start[2])
                    drawn.crashed = end[3] if i == count else start[3]
                    drawn.road = scene.road
                    vehicles[id(vehicle)] = drawn
                scene.road.vehicles = list(vehicles.values())
                scene.controlled_vehicles = [vehicles[id(v)] for v in native.controlled_vehicles]
                seconds = (previous["steps"] + fraction * (native.steps - previous["steps"])) / frequency
                try:
                    self.env = scene
                    self._draw_frame(seconds)
                finally:
                    self.env = native
        self.previous = current

    def handle_events(self):
        while True:
            for event in pygame.event.get():
                if event.type == pygame.QUIT or (event.type == pygame.KEYDOWN and event.key == pygame.K_ESCAPE):
                    raise PlaybackStopped
                if event.type == pygame.KEYDOWN and event.key == pygame.K_SPACE:
                    self.paused = not self.paused
                    pygame.display.set_caption("PAUSED | Space: resume | Esc: quit")
            if not self.paused:
                return
            self.clock.tick(30)


def make_playback_env(metadata, *, live=True, speed=1.0, fps=30):
    """Restore the saved task; override presentation settings only."""
    settings = deepcopy(metadata["native_environment"])
    frequency = settings["simulation_frequency"]
    if fps < frequency or fps % frequency:
        raise ValueError(f"--fps must be a whole multiple of the saved {frequency} Hz physics rate (for example 30 or 60)")
    factor = 960 / settings.get("screen_width", 600)
    settings.update(screen_width=960,
                    screen_height=round(settings.get("screen_height", 150) * factor),
                    scaling=settings.get("scaling", 5.5) * factor,
                    offscreen_rendering=not live, real_time_rendering=False)
    # Explicit rendering avoids constructor-time windows before controls exist.
    base = gym.make(metadata.get("environment_id", "highway-v0"),
                    render_mode="rgb_array", config=settings)
    label = f"{metadata['reward']} / training seed {metadata['train_seed']}"
    try:
        base.unwrapped.viewer = PlaybackViewer(base.unwrapped, live=live, speed=speed, label=label, fps=fps)
        return SafetyReward(base, metadata["reward"], metadata["config"]["rewards"])
    except Exception:
        base.close()
        raise


def watch_model(path, *, episodes=1, seed_start=50000, speed=1.0, gif_dir=None, max_steps=None, fps=30):
    path = Path(path).resolve()
    metadata = json.loads(path.with_suffix(".json").read_text(encoding="utf-8"))
    model_hash = hashlib.sha256(path.read_bytes()).hexdigest()
    if metadata.get("model_sha256") and model_hash != metadata["model_sha256"]:
        raise ValueError(f"Saved model checksum does not match its metadata: {path}")
    if episodes <= 0 or not 0 <= seed_start <= seed_start + episodes - 1 < 2**32:
        raise ValueError("Provide positive episodes with traffic seeds fitting uint32")
    if gif_dir is not None:
        gif_frame_durations(1, fps, speed)  # Validate before loading or rendering.
    torch.set_num_threads(1)
    model = {"DQN": DQN, "PPO": PPO}[metadata.get("algorithm", "PPO")].load(path, device="cpu")
    env = make_playback_env(metadata, live=gif_dir is None, speed=speed, fps=fps)
    viewer = env.unwrapped.viewer
    print(f"Loaded {path.name}\nTask: {env.unwrapped.spec.id}; deterministic actions; green car = agent.", flush=True)
    print(f"Display: {fps} FPS; physics: {env.unwrapped.config['simulation_frequency']} Hz; "
          f"agent decisions: {env.unwrapped.config['policy_frequency']} Hz. Extra display frames are interpolated.", flush=True)
    if gif_dir is None:
        print("Space pauses/resumes. Esc, window close or Ctrl+C exits. Arrow keys do not drive the agent.", flush=True)
    summaries = []
    try:
        for scenario in range(seed_start, seed_start + episodes):
            viewer.frames.clear()
            viewer.previous = None
            viewer.scenario, viewer.action = scenario, "START"
            observation, _ = env.reset(seed=scenario)
            env.render()
            speeds, actions = [], [0] * 5
            terminated = truncated = False
            while not (terminated or truncated) and (max_steps is None or len(speeds) < max_steps):
                action = int(model.predict(observation, deterministic=True)[0])
                viewer.action = ACTIONS[action]
                observation, _, terminated, truncated, _ = env.step(action)
                speeds.append(float(abs(env.unwrapped.vehicle.speed)))
                actions[action] += 1
                env.render()
            summary = dict(model=str(path), model_sha256=model_hash, reward=metadata["reward"],
                           train_seed=metadata["train_seed"], eval_seed=scenario, steps=len(speeds),
                           collision=int(env.unwrapped.vehicle.crashed), mean_speed_mps=float(np.mean(speeds)),
                           episode_complete=bool(terminated or truncated),
                           render_fps=fps, simulation_frequency=env.unwrapped.config["simulation_frequency"],
                           policy_frequency=env.unwrapped.config["policy_frequency"],
                           display_interpolation=fps > env.unwrapped.config["simulation_frequency"],
                           **{f"{name.lower()}_actions": count for name, count in zip(ACTIONS, actions)})
            if gif_dir is not None:
                destination = Path(gif_dir).resolve()
                destination.mkdir(parents=True, exist_ok=True)
                gif = destination / f"{metadata['reward']}_seed{metadata['train_seed']}_scenario{scenario}_fps{fps}_{timestamp()}.gif"
                durations = gif_frame_durations(len(viewer.frames), fps, speed)
                viewer.frames[0].save(gif, save_all=True, append_images=viewer.frames[1:],
                                      duration=durations, loop=0)
                summary.update(gif=str(gif), frames=len(viewer.frames), playback_duration_ms=sum(durations),
                               purpose="Visual playback only; excluded from formal study results")
                gif.with_suffix(".json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
                print(f"Saved {gif}", flush=True)
            print(f"Traffic seed {scenario}: {len(speeds)} steps, collision={summary['collision']}, "
                  f"mean speed={summary['mean_speed_mps']:.3f} m/s", flush=True)
            summaries.append(summary)
    finally:
        viewer.frames.clear()
        env.close()
    return summaries


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=REPORT_CONFIG)
    selection = parser.add_mutually_exclusive_group()
    selection.add_argument("--reward", choices=(*REWARDS, "all"), default="M1")
    selection.add_argument("--model", type=Path, help="a saved model ZIP with its JSON sidecar")
    parser.add_argument("--seed", type=seed_value, default=0, help="training seed selecting the model")
    parser.add_argument("--seed-start", type=seed_value, default=50000, help="first traffic scenario seed")
    parser.add_argument("--episodes", type=positive_int, default=1)
    parser.add_argument("--speed", type=playback_speed, default=1.0, help="playback multiplier; 0.5 = half speed")
    parser.add_argument("--fps", type=positive_int, default=30,
                        help="display FPS, default 30; whole multiple of the saved physics rate (5 or 15 Hz)")
    parser.add_argument("--gif-dir", type=Path, help="export GIFs here instead of opening a window")
    parser.add_argument("--max-steps", type=positive_int, help="stop a visual clip after this many decisions")
    args = parser.parse_args(argv)
    if args.seed_start + args.episodes - 1 >= 2**32:
        parser.error("the final traffic seed must fit uint32")
    if args.model:
        paths = [args.model]
    else:
        config = load_config(args.config)
        rewards = selected_rewards(args.reward)
        manifest = Path(config["output_dir"]) / "study.json"
        study = json.loads(manifest.read_text()) if manifest.exists() else {}
        if study.get("stage") == "complete" and all(f"{r}_seed{args.seed}" in study.get("runs", {}) for r in rewards):
            paths = [Path(study["runs"][f"{r}_seed{args.seed}"]["model"]) for r in rewards]
        else:
            paths = latest_models(config["output_dir"], rewards, args.seed)
    try:
        for path in paths:
            watch_model(path, episodes=args.episodes, seed_start=args.seed_start, speed=args.speed,
                        gif_dir=args.gif_dir, max_steps=args.max_steps, fps=args.fps)
    except (PlaybackStopped, KeyboardInterrupt):
        print("Playback stopped.", flush=True)


if __name__ == "__main__":
    main()
