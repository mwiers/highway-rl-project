"""Rendering must preserve the saved task and keep keyboard input out of driving."""

from copy import deepcopy

import numpy as np
import pygame
import pytest

from highway_rl.config import load_config
from highway_rl.environment import make_env
from highway_rl.watch import make_playback_env, PlaybackStopped, gif_frame_durations


@pytest.mark.parametrize("environment,fps", [("highway-fast-v0", 5), ("highway-fast-v0", 30),
                                            ("highway-fast-v0", 60), ("highway-v0", 30)])
def test_rendering_preserves_observations_rewards_and_physics(monkeypatch, environment, fps):
    monkeypatch.setenv("SDL_VIDEODRIVER", "dummy")
    config = load_config()
    config["environment"] = {"id": environment}
    original = make_env(config, "M2")
    playback = None
    try:
        metadata = dict(native_environment=deepcopy(original.unwrapped.config),
                        environment_id=environment, reward="M2", train_seed=0, config=config)
        playback = make_playback_env(metadata, live=False, fps=fps)
        a, _ = original.reset(seed=50000)
        b, _ = playback.reset(seed=50000)
        np.testing.assert_array_equal(a, b)
        playback.render()
        for action in (3, 0, 1, 4, 2):
            a, ar, at, ac, ai = original.step(action)
            b, br, bt, bc, bi = playback.step(action)
            playback.render()
            np.testing.assert_array_equal(a, b)
            assert (ar, at, ac, ai["ttc_s"], ai["thw_s"]) == (br, bt, bc, bi["ttc_s"], bi["thw_s"])
            for left, right in zip(original.unwrapped.road.vehicles, playback.unwrapped.road.vehicles):
                np.testing.assert_array_equal(left.position, right.position)
                assert left.speed == right.speed
        frames = playback.unwrapped.viewer.frames
        assert len(frames) == 1 + 5 * fps  # Initial frame plus five seconds of display frames.
        assert any(high > low for low, high in frames[-1].crop((0, 32, 960, 272)).getextrema())
    finally:
        original.close()
        if playback is not None:
            playback.unwrapped.viewer.frames.clear()
            playback.close()


def test_interpolation_draws_copies_between_real_states(monkeypatch):
    monkeypatch.setenv("SDL_VIDEODRIVER", "dummy")
    config = load_config()
    config["environment"] = {"id": "highway-fast-v0"}
    original = make_env(config)
    metadata = dict(native_environment=deepcopy(original.unwrapped.config),
                    environment_id="highway-fast-v0", reward="M0", train_seed=0, config=config)
    original.close()
    env = make_playback_env(metadata, live=False, fps=30)
    try:
        env.reset(seed=50000)
        native, viewer = env.unwrapped, env.unwrapped.viewer
        start = native.vehicle.position.copy()
        env.render()
        target = start + np.array([6.0, 3.0])
        native.vehicle.position = target.copy()
        native.steps = 1
        drawn = []

        def capture(seconds):
            assert viewer.env is not native
            assert viewer.env.vehicle is not native.vehicle
            np.testing.assert_array_equal(native.vehicle.position, target)
            drawn.append((seconds, viewer.env.vehicle.position.copy()))

        monkeypatch.setattr(viewer, "_draw_frame", capture)
        env.render()
        assert len(drawn) == 6
        for i, (seconds, position) in enumerate(drawn, 1):
            assert seconds == pytest.approx(i / 30)
            np.testing.assert_allclose(position, start + np.array([i, i / 2]))
        assert viewer.env is native
        np.testing.assert_array_equal(native.vehicle.position, target)
    finally:
        env.close()


@pytest.mark.parametrize("fps", [30, 60])
def test_gif_timing_preserves_playback_speed(fps):
    durations = gif_frame_durations(30 * fps, fps, 1)
    assert sum(durations) == 30000
    assert all(ms > 0 and ms % 10 == 0 for ms in durations)
    assert sum(gif_frame_durations(30 * fps, fps, 0.5)) == 60000


def test_viewer_quits_and_ignores_driving_keys(monkeypatch):
    monkeypatch.setenv("SDL_VIDEODRIVER", "dummy")
    config = load_config()
    config["environment"] = {"id": "highway-fast-v0"}
    original = make_env(config)
    metadata = dict(native_environment=deepcopy(original.unwrapped.config),
                    environment_id="highway-fast-v0", reward="M0", train_seed=0, config=config)
    original.close()
    env = make_playback_env(metadata, live=True)
    try:
        env.reset(seed=50000)
        viewer = env.unwrapped.viewer
        before = env.unwrapped.vehicle.target_speed
        pygame.event.clear()
        pygame.event.post(pygame.event.Event(pygame.KEYDOWN, key=pygame.K_UP))
        viewer.handle_events()
        assert env.unwrapped.vehicle.target_speed == before
        pygame.event.post(pygame.event.Event(pygame.KEYDOWN, key=pygame.K_SPACE))
        pygame.event.post(pygame.event.Event(pygame.KEYDOWN, key=pygame.K_SPACE))
        viewer.handle_events()
        assert not viewer.paused
        pygame.event.post(pygame.event.Event(pygame.QUIT))
        with pytest.raises(PlaybackStopped):
            viewer.handle_events()
    finally:
        env.close()
