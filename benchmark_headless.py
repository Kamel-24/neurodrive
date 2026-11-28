"""Headless throughput benchmark for NeuroDrive.

Run from the project root:
    python benchmark_headless.py --steps 20000 --level medium --policy accel
"""

from __future__ import annotations

import argparse
import os
import time

os.environ.setdefault("SDL_VIDEODRIVER", "dummy")
os.environ.setdefault("SDL_AUDIODRIVER", "dummy")

import numpy as np
import pygame

from env.config import DEFAULT_LEVEL, LEVEL_NAMES, NUM_ACTIONS
from env.game_core import Simulation
from env.sensors import RaySensor


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--steps", type=int, default=100_000)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--level", choices=LEVEL_NAMES, default=DEFAULT_LEVEL)
    parser.add_argument("--policy", choices=["random", "accel", "stopgo", "autopilot"], default="accel")
    return parser.parse_args()


def choose_action(policy: str, rng: np.random.Generator, step: int, sim: Simulation, sensor: RaySensor) -> int:
    if policy == "random":
        return int(rng.integers(0, NUM_ACTIONS))
    if policy == "accel":
        return 5
    if policy == "autopilot":
        obs = sensor.scan(sim.car.x, sim.car.y, sim.get_all_obstacle_rects(), sim.road)
        # rays: [-45,-30,-15,0,15,30,45] normalized 0..1
        front = float(obs[3])
        left = float(min(obs[0], obs[1], obs[2]))
        right = float(min(obs[4], obs[5], obs[6]))
        if front < 0.20 or min(left, right) < 0.10:
            # steer away from closer side
            if left < right - 0.02:
                steer = 2  # right
            elif right < left - 0.02:
                steer = 0  # left
            else:
                steer = 1
            speed = 1 if front < 0.12 else 2
            return steer * 3 + speed
        return 5  # stay, accel
    phase = (step // 300) % 2
    return 5 if phase == 0 else 3


def main() -> None:
    args = parse_args()
    if args.steps <= 0:
        raise SystemExit("--steps must be positive")

    sim = Simulation(render_mode=None, seed=args.seed, level=args.level)
    sensor = RaySensor()
    rng = np.random.default_rng(args.seed)
    sim.reset(seed=args.seed)

    resets = 0
    start = time.perf_counter()
    for i in range(args.steps):
        action = choose_action(args.policy, rng, i, sim, sensor)
        info = sim.step(action)
        if info["done"]:
            sim.reset()
            resets += 1
    elapsed = time.perf_counter() - start

    sps = args.steps / elapsed if elapsed > 0 else float("inf")
    safe_rem = getattr(sim, "safe_path_removals", 0)
    print(f"Level:                {sim.level['name']}")
    print(f"Policy:               {args.policy}")
    print(f"Render mode:          {sim.render_mode}")
    print(f"Display initialized:  {pygame.display.get_init()}")
    print(f"Steps:                {args.steps:,}")
    print(f"Episode resets:       {resets:,}")
    print(f"Safe-path removals:   {safe_rem:,}")
    print(f"Elapsed:              {elapsed:.3f} s")
    print(f"Steps/sec:            {sps:,.0f}")

    sim.close()


if __name__ == "__main__":
    main()
