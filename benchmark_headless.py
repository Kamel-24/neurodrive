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


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--steps", type=int, default=100_000)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--level", choices=LEVEL_NAMES, default=DEFAULT_LEVEL)
    parser.add_argument("--policy", choices=["random", "accel", "stopgo"], default="accel")
    return parser.parse_args()


def choose_action(policy: str, rng: np.random.Generator, step: int) -> int:
    if policy == "random":
        return int(rng.integers(0, NUM_ACTIONS))
    if policy == "accel":
        return 5
    phase = (step // 300) % 2
    return 5 if phase == 0 else 3


def main() -> None:
    args = parse_args()
    if args.steps <= 0:
        raise SystemExit("--steps must be positive")

    sim = Simulation(render_mode=None, seed=args.seed, level=args.level)
    rng = np.random.default_rng(args.seed)
    sim.reset(seed=args.seed)

    resets = 0
    start = time.perf_counter()
    for i in range(args.steps):
        action = choose_action(args.policy, rng, i)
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
