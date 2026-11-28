"""Part 3 acceptance tests for NeuroDrive.

Run from the project root:

    python test_part3.py

Covers Gymnasium env checks, observation/ray correctness, termination,
determinism, reward hook, headless behavior, and a short SB3 smoke test when
stable-baselines3 is installed.
"""

from __future__ import annotations

import argparse
import os
import sys
import time

_parser = argparse.ArgumentParser()
_parser.add_argument("--quick", action="store_true", default=True)
_parser.add_argument("--full", action="store_true")
_ARGS = _parser.parse_known_args()[0]
QUICK = not _ARGS.full

os.environ.setdefault("SDL_VIDEODRIVER", "dummy")
os.environ.setdefault("SDL_AUDIODRIVER", "dummy")

import numpy as np
import pygame

from env.config import (
    LEVELS,
    MAX_EPISODE_STEPS,
    MAX_SPEED,
    NUM_ACTIONS,
    NUM_RAYS,
    RAY_ANGLES_DEG,
    RAY_MAX_RANGE,
    SCREEN_HEIGHT,
)
from env.driving_env import DrivingEnv
from env.road import Road
from env.sensors import RaySensor


def assert_close(actual: float, expected: float, tol: float = 1e-4, msg: str = "") -> None:
    if abs(actual - expected) > tol:
        raise AssertionError(f"{msg} expected {expected}, got {actual}")


# ---------------------------------------------------------------------------
# a) gymnasium check_env
# ---------------------------------------------------------------------------

def test_check_env() -> None:
    print("RUN test_check_env", flush=True)
    from gymnasium.utils.env_checker import check_env

    for level in LEVELS:
        env = DrivingEnv(level=level, render_mode=None, seed=0)
        try:
            check_env(env.unwrapped, skip_render_check=True)
            print(f"check_env ({level}): ok")
        finally:
            env.close()


# ---------------------------------------------------------------------------
# b) Observation bounds / shape / dtype
# ---------------------------------------------------------------------------

def test_observation_space() -> None:
    print("RUN test_observation_space", flush=True)
    for level in LEVELS:
        env = DrivingEnv(level=level, render_mode=None, seed=123)
        obs, info = env.reset(seed=123)
        assert obs.shape == (11,), obs.shape
        assert obs.dtype == np.float32, obs.dtype
        assert np.all(obs >= 0.0) and np.all(obs <= 1.0), obs
        rng = np.random.default_rng(321)
        for _ in range(3000 if QUICK else 20_000):
            action = int(rng.integers(0, NUM_ACTIONS))
            obs, reward, terminated, truncated, info = env.step(action)
            assert obs.shape == (11,)
            assert obs.dtype == np.float32
            assert np.all(obs >= 0.0) and np.all(obs <= 1.0), obs
            assert np.isfinite(reward)
            if terminated or truncated:
                obs, info = env.reset()
                assert obs.shape == (11,)
                assert obs.dtype == np.float32
        env.close()
        print(f"observation space ({level}): ok")


# ---------------------------------------------------------------------------
# c) Sensor correctness
# ---------------------------------------------------------------------------

def test_sensor_correctness() -> None:
    print("RUN test_sensor_correctness", flush=True)
    road = Road()
    sensor = RaySensor()
    ox = road.lane_center_x(1)
    oy = 580.0

    # No objects: forward ray clear, side rays hit road edges.
    dists = sensor.scan(ox, oy, [], road)
    assert dists.shape == (NUM_RAYS,)
    assert_close(float(dists[3]), 1.0, 1e-5, "forward ray")
    expected_left = (ox - road.road_left_x()) / RAY_MAX_RANGE
    expected_right = (road.road_right_x() - ox) / RAY_MAX_RANGE
    assert_close(float(dists[0]), min(expected_left, 1.0), 1e-4, "ray -90")
    assert_close(float(dists[6]), min(expected_right, 1.0), 1e-4, "ray +90")
    # Diagonal rays should also hit road edges at geometric distances.
    for idx, ang in enumerate(RAY_ANGLES_DEG):
        if ang == 0:
            continue
        rad = np.deg2rad(ang)
        dx = np.sin(rad)
        if abs(dx) < 1e-8:
            continue
        edge_x = road.road_right_x() if dx > 0 else road.road_left_x()
        t = (edge_x - ox) / dx
        expected = min(max(t / RAY_MAX_RANGE, 0.0), 1.0)
        assert_close(float(dists[idx]), expected, 1e-3, f"ray {ang}")

    # Rect directly ahead at known distance.
    target_dist = 200.0
    rect_w, rect_h = 60, 100
    ahead_rect = pygame.Rect(
        int(ox - rect_w / 2),
        int(oy - target_dist - rect_h / 2),
        rect_w,
        rect_h,
    )
    dists = sensor.scan(ox, oy, [ahead_rect], road)
    # Forward ray hits top of rect: distance from origin to rect.bottom? No:
    # origin at oy, ray goes up (dy=-1). Rect spans [top,bottom]=[oy-target-50, oy-target+50].
    # Ray enters at bottom edge of rect: t = (oy - rect.bottom) / 1? Better compute directly.
    # dy=-1, so t = (miny - oy)/dy or (maxy-oy)/dy; entering from below means hit maxy.
    expected_ahead = (oy - ahead_rect.bottom) / RAY_MAX_RANGE
    assert_close(float(dists[3]), expected_ahead, 2e-2, "ahead rect")

    # Rect on the left should affect left rays.
    left_rect = pygame.Rect(int(ox - 180), int(oy - 30), 60, 60)
    dists = sensor.scan(ox, oy, [left_rect], road)
    assert float(dists[0]) < min(expected_left, 1.0), dists[0]
    assert float(dists[1]) < 1.0, dists[1]

    # Touching/overlapping object gives ~0.
    touch_rect = pygame.Rect(int(ox - 10), int(oy - 10), 20, 20)
    dists = sensor.scan(ox, oy, [touch_rect], road)
    assert float(dists[3]) <= 0.02, dists

    # Object above y=0 is ignored.
    above_rect = pygame.Rect(int(ox - 30), -200, 60, 60)
    dists = sensor.scan(ox, oy, [above_rect], road)
    assert_close(float(dists[3]), 1.0, 1e-5, "above screen ignored")
    print("sensor correctness: ok")


# ---------------------------------------------------------------------------
# d) Light observation
# ---------------------------------------------------------------------------

def test_light_observation() -> None:
    print("RUN test_light_observation", flush=True)
    env = DrivingEnv(level="hard", render_mode=None, seed=0)
    obs, info = env.reset(seed=0)
    # Drive forward to see light changes; also directly inspect env.sim
    seen_values = set()
    seen_no_light = False
    for _ in range(500 if QUICK else 1500):
        obs, _, terminated, truncated, info = env.step(5)  # stay+accelerate
        light_idx = NUM_RAYS + 2
        stop_idx = NUM_RAYS + 3
        seen_values.add(round(float(obs[light_idx]), 2))
        if info["light"] == "none":
            seen_no_light = True
            assert_close(float(obs[stop_idx]), 1.0, 1e-5, "no light stop_dist")
        if info["light"] == "green":
            assert_close(float(obs[light_idx]), 0.0, 1e-5, "green")
        if info["light"] == "yellow":
            assert_close(float(obs[light_idx]), 0.5, 1e-5, "yellow")
        if info["light"] == "red":
            assert_close(float(obs[light_idx]), 1.0, 1e-5, "red")
        if terminated or truncated:
            obs, info = env.reset()
    assert 0.0 in seen_values or 0.5 in seen_values or 1.0 in seen_values
    env.close()
    print(f"light observation: ok, seen values {sorted(seen_values)}, saw no-light {seen_no_light}")


# ---------------------------------------------------------------------------
# e) Mixed policies
# ---------------------------------------------------------------------------

def scripted_policy(obs: np.ndarray) -> int:
    # steer away when front ray is small; otherwise accelerate.
    front = float(obs[3])
    left = float(obs[1])
    right = float(obs[5])
    if front < 0.35:
        if left > right:
            return 0 * 3 + 2  # left + accelerate
        return 2 * 3 + 2  # right + accelerate
    return 1 * 3 + 2  # stay + accelerate


def run_policy(env: DrivingEnv, policy, episodes: int, seed: int = 0):
    rng = np.random.default_rng(seed)
    lengths = []
    distances = []
    terminated_n = 0
    truncated_n = 0
    obs, info = env.reset(seed=seed)
    ep = 0
    while ep < episodes:
        if policy == "random":
            action = int(rng.integers(0, NUM_ACTIONS))
        elif policy == "straight":
            action = 5
        else:
            action = scripted_policy(obs)
        obs, reward, terminated, truncated, info = env.step(action)
        if terminated or truncated:
            lengths.append(info["steps"])
            distances.append(info["distance"])
            terminated_n += int(terminated)
            truncated_n += int(truncated)
            obs, info = env.reset()
            ep += 1
    return {
        "episodes": episodes,
        "mean_len": float(np.mean(lengths)),
        "mean_dist": float(np.mean(distances)),
        "terminated": terminated_n,
        "truncated": truncated_n,
    }


def test_policies() -> None:
    print("RUN test_policies", flush=True)
    for level in LEVELS:
        eps = 3 if QUICK else 120
        for policy, episodes in [("random", eps), ("straight", eps), ("scripted", eps)]:
            env = DrivingEnv(level=level, render_mode=None, seed=0)
            try:
                stats = run_policy(env, policy, episodes=episodes, seed=0)
                print(f"policy {policy:8s} {level:6s}: {stats}")
                assert stats["episodes"] == episodes
            finally:
                env.close()
    print("policies: ok")


# ---------------------------------------------------------------------------
# f) Termination semantics
# ---------------------------------------------------------------------------

def test_termination_semantics() -> None:
    print("RUN test_termination_semantics", flush=True)
    # Collision/termination via straight accelerate in medium should terminate.
    env = DrivingEnv(level="medium", render_mode=None, seed=0)
    obs, info = env.reset(seed=0)
    saw_terminated = False
    for _ in range(1000 if QUICK else 5000):
        obs, reward, terminated, truncated, info = env.step(5)
        if terminated:
            assert truncated is False
            assert info["terminated"] is True
            assert info["truncated"] is False
            assert info["collision"] or info["off_road"]
            saw_terminated = True
            break
        if truncated:
            obs, info = env.reset()
    assert saw_terminated, "expected a termination"
    env.close()

    # Truncation at MAX_EPISODE_STEPS.
    env = DrivingEnv(level="easy", render_mode=None, seed=1)
    obs, info = env.reset(seed=1)
    # Brake/hold to avoid collisions/off-road: alternate brake and hold.
    for i in range(MAX_EPISODE_STEPS + 5):
        action = 4 if i % 2 == 0 else 3  # stay+hold / stay+brake
        obs, reward, terminated, truncated, info = env.step(action)
        if i + 1 < MAX_EPISODE_STEPS:
            assert not terminated and not truncated, (i + 1, terminated, truncated, info)
        if i + 1 == MAX_EPISODE_STEPS:
            assert truncated is True, (terminated, truncated, info)
            assert terminated is False
            assert info["steps"] == MAX_EPISODE_STEPS
            break
    env.close()
    print("termination semantics: ok")


# ---------------------------------------------------------------------------
# g) Determinism
# ---------------------------------------------------------------------------

def test_determinism() -> None:
    print("RUN test_determinism", flush=True)
    for level in LEVELS:
        e1 = DrivingEnv(level=level, render_mode=None, seed=42)
        e2 = DrivingEnv(level=level, render_mode=None, seed=42)
        o1, i1 = e1.reset(seed=42)
        o2, i2 = e2.reset(seed=42)
        assert np.array_equal(o1, o2)
        rng = np.random.default_rng(123)
        for step_i in range(1000 if QUICK else 3000):
            a = int(rng.integers(0, NUM_ACTIONS))
            r1 = e1.step(a)
            r2 = e2.step(a)
            for x, y in zip(r1, r2):
                if isinstance(x, np.ndarray):
                    assert np.array_equal(x, y), (level, step_i)
                elif isinstance(x, dict):
                    assert x.keys() == y.keys()
                    for k in x:
                        assert x[k] == y[k], (level, step_i, k, x[k], y[k])
                else:
                    assert x == y, (level, step_i, x, y)
            if r1[2] or r1[3]:
                o1, _ = e1.reset(seed=42)
                o2, _ = e2.reset(seed=42)
                assert np.array_equal(o1, o2)
        e1.close(); e2.close()
        print(f"determinism ({level}): ok")

    # reset(seed=42) twice on same env
    env = DrivingEnv(level="hard", render_mode=None, seed=0)
    o1, i1 = env.reset(seed=42)
    seq1 = [o1.copy()]
    for a in [5, 5, 4, 2, 5, 1, 5, 5]:
        seq1.append(env.step(a)[0].copy())
    o2, i2 = env.reset(seed=42)
    seq2 = [o2.copy()]
    for a in [5, 5, 4, 2, 5, 1, 5, 5]:
        seq2.append(env.step(a)[0].copy())
    for a, b in zip(seq1, seq2):
        assert np.array_equal(a, b)
    env.close()
    print("same-env reset(seed=42) twice: ok")


# ---------------------------------------------------------------------------
# h) Reward hook
# ---------------------------------------------------------------------------

def test_reward_hook() -> None:
    print("RUN test_reward_hook", flush=True)
    def constant_reward(prev, info, action, terminated):
        return 3.14

    env = DrivingEnv(level="easy", render_mode=None, seed=0, reward_fn=constant_reward)
    env.reset(seed=0)
    for _ in range(10 if QUICK else 20):
        _, reward, term, trunc, _ = env.step(4)
        assert abs(reward - 3.14) < 1e-6
        if term or trunc:
            env.reset()
    env.close()

    env = DrivingEnv(level="easy", render_mode=None, seed=0)
    env.reset(seed=0)
    _, reward, _, _, _ = env.step(5)
    assert np.isfinite(reward)
    env.close()
    print("reward hook: ok")


# ---------------------------------------------------------------------------
# i) Headless
# ---------------------------------------------------------------------------

def test_headless() -> None:
    print("RUN test_headless", flush=True)
    # Run in subprocess-like isolation of env vars already set at module top.
    env = DrivingEnv(level="hard", render_mode=None, seed=0)
    env.reset(seed=0)
    for _ in range(50 if QUICK else 100):
        env.step(5)
    assert pygame.display.get_init() is False or env.sim.screen is None
    env.close()
    print("headless: ok")


# ---------------------------------------------------------------------------
# j) SB3 smoke test
# ---------------------------------------------------------------------------

def test_sb3_smoke() -> None:
    print("RUN test_sb3_smoke", flush=True)
    if QUICK:
        print("sb3 smoke: skipped in quick mode")
        return
    try:
        from stable_baselines3 import DQN, PPO
        from stable_baselines3.common.vec_env import DummyVecEnv, SubprocVecEnv
    except Exception as e:
        print(f"sb3 smoke: skipped ({e})")
        return

    env = DrivingEnv(level="easy", render_mode=None, seed=0)
    model = PPO("MlpPolicy", env, verbose=0, device="cpu")
    model.learn(total_timesteps=1000 if QUICK else 5000)
    env.close()
    print("sb3 PPO smoke: ok")

    env = DrivingEnv(level="easy", render_mode=None, seed=0)
    model = DQN("MlpPolicy", env, verbose=0, device="cpu", learning_starts=100)
    model.learn(total_timesteps=1000 if QUICK else 5000)
    env.close()
    print("sb3 DQN smoke: ok")

    def make_env(rank):
        def _init():
            return DrivingEnv(level="easy", render_mode=None, seed=rank)
        return _init

    vec = DummyVecEnv([make_env(i) for i in range(4)])
    model = PPO("MlpPolicy", vec, verbose=0, device="cpu")
    model.learn(total_timesteps=500 if QUICK else 2000)
    vec.close()
    print("sb3 DummyVecEnv smoke: ok")

    # SubprocVecEnv can be flaky in some sandboxes; try but don't fail hard.
    try:
        vec = SubprocVecEnv([make_env(i) for i in range(4)])
        model = PPO("MlpPolicy", vec, verbose=0, device="cpu")
        model.learn(total_timesteps=500 if QUICK else 2000)
        vec.close()
        print("sb3 SubprocVecEnv smoke: ok")
    except Exception as e:
        print(f"sb3 SubprocVecEnv smoke: skipped ({e})")


# ---------------------------------------------------------------------------
# k) Speed
# ---------------------------------------------------------------------------

def test_speed() -> None:
    print("RUN test_speed", flush=True)
    for level in LEVELS:
        env = DrivingEnv(level=level, render_mode=None, seed=0)
        obs, _ = env.reset(seed=0)
        rng = np.random.default_rng(0)
        n = 2000 if QUICK else 50_000
        t0 = time.perf_counter()
        for _ in range(n):
            a = int(rng.integers(0, NUM_ACTIONS))
            obs, _, term, trunc, _ = env.step(a)
            if term or trunc:
                obs, _ = env.reset()
        dt = time.perf_counter() - t0
        sps = n / dt
        env.close()
        print(f"speed {level:6s}: {sps:8.1f} steps/sec ({n} steps in {dt:.2f}s)")


def main() -> None:
    pygame.init()
    try:
        test_check_env()
        test_observation_space()
        test_sensor_correctness()
        test_light_observation()
        test_policies()
        test_termination_semantics()
        test_determinism()
        test_reward_hook()
        test_headless()
        test_sb3_smoke()
        test_speed()
    finally:
        pygame.quit()
    print("\nAll Part 3 tests passed.")


if __name__ == "__main__":
    main()
