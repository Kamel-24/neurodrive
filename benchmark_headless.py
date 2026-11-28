"""Headless throughput benchmark for NeuroDrive.

Run from the project root:
    python benchmark_headless.py --steps 100000 --level easy

No window or display is created. The reported steps/sec includes physics,
traffic, obstacles, traffic light, collision checks, and episode resets.
"""

from __future__ import annotations

import argparse
import os
import time

# Must be set before pygame initializes any subsystem. Simulation also sets
# these defensively in headless mode.
os.environ.setdefault("SDL_VIDEODRIVER", "dummy")
os.environ.setdefault("SDL_AUDIODRIVER", "dummy")

import numpy as np
import pygame

from env.config import DEFAULT_LEVEL, LEVEL_NAMES, NUM_ACTIONS
from env.game_core import Simulation


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--steps",
        type=int,
        default=100_000,
        help="number of simulation steps to run (default: 100000)",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="numpy Generator seed (default: 42)",
    )
    parser.add_argument(
        "--level",
        choices=LEVEL_NAMES,
        default=DEFAULT_LEVEL,
        help="level to benchmark (default: easy)",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if args.steps <= 0:
        raise SystemExit("--steps must be positive")

    sim = Simulation(render_mode=None, seed=args.seed, level=args.level)
    rng = np.random.default_rng(args.seed)
    sim.reset(seed=args.seed)

    resets = 0
    start = time.perf_counter()
    for _ in range(args.steps):
        action = int(rng.integers(0, NUM_ACTIONS))
        info = sim.step(action)
        if info["done"]:
            sim.reset()
            resets += 1
    elapsed = time.perf_counter() - start

    steps_per_second = args.steps / elapsed if elapsed > 0 else float("inf")
    print(f"Level:                {sim.level['name']}")
    print(f"Render mode:          {sim.render_mode}")
    print(f"Display initialized:  {pygame.display.get_init()}")
    print(f"Steps:                {args.steps:,}")
    print(f"Episode resets:       {resets:,}")
    print(f"Safe-path removals:   {sim.safe_path_removals:,}")
    print(f"Elapsed:              {elapsed:.3f} s")
    print(f"Steps/sec:            {steps_per_second:,.0f}")

    sim.close()


if __name__ == "__main__":
    main()
