"""Regression test: visible objects must never disappear."""

from __future__ import annotations

import argparse
import os
import time

os.environ.setdefault("SDL_VIDEODRIVER", "dummy")
os.environ.setdefault("SDL_AUDIODRIVER", "dummy")

import pygame

from env.config import SCREEN_HEIGHT
from env.game_core import Simulation


def visible(rect: pygame.Rect) -> bool:
    return rect.bottom > 0 and rect.top < SCREEN_HEIGHT


class StayAccel:
    def action(self, step: int, info: dict, sim: Simulation) -> int:
        return 5


class LaneChange60:
    def __init__(self) -> None:
        self.dir = 0

    def action(self, step: int, info: dict, sim: Simulation) -> int:
        if step % 60 == 0:
            self.dir = 2 if self.dir == 0 else 0
        return self.dir * 3 + 2


class StopGo:
    def action(self, step: int, info: dict, sim: Simulation) -> int:
        phase = (step // 120) % 3
        return 5 if phase != 1 else 3


POLICIES = {
    "stay_accel": StayAccel,
    "lane_change_60": LaneChange60,
    "stop_go": StopGo,
}


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser()
    p.add_argument("--quick", action="store_true")
    p.add_argument("--full", action="store_true")
    p.add_argument("--steps", type=int, default=None)
    p.add_argument("--seeds", type=int, default=None)
    p.add_argument("--levels", nargs="+", default=["medium", "hard"])
    p.add_argument("--policies", nargs="+", default=list(POLICIES.keys()))
    return p.parse_args()


def main() -> None:
    args = parse_args()
    if args.full:
        steps = args.steps or 20000
        seeds = args.seeds or 5
    else:
        steps = args.steps or 3000
        seeds = args.seeds or 2

    t_all = time.perf_counter()
    for level in args.levels:
        for name in args.policies:
            cls = POLICIES[name]
            for seed in range(seeds):
                case_t0 = time.perf_counter()
                sim = Simulation(render_mode=None, seed=seed, level=level)
                info = sim.reset(seed=seed)
                pol = cls()
                for step in range(steps):
                    traffic_before = {id(c): c.get_rect().copy() for c in sim.traffic.cars}
                    obs_before = {id(o): o.get_rect().copy() for o in sim.obstacle_manager.obstacles}
                    action = pol.action(step, info, sim)
                    info = sim.step(action)
                    after_ids = {id(c) for c in sim.traffic.cars} | {id(o) for o in sim.obstacle_manager.obstacles}
                    for cid, rect in traffic_before.items():
                        if cid not in after_ids:
                            assert not visible(rect), f"Visible traffic disappeared: {level} {name} seed={seed} step={step} {rect}"
                    for oid, rect in obs_before.items():
                        if oid not in after_ids:
                            assert not visible(rect), f"Visible obstacle disappeared: {level} {name} seed={seed} step={step} {rect}"
                    assert sim.visible_safe_path_removals == 0
                    if info["done"]:
                        sim.reset()
                elapsed = time.perf_counter() - case_t0
                print(f"PASS {level} {name} seed={seed} steps={steps} elapsed={elapsed:.2f}s")
                sim.close()
    print(f"All visible-disappearance checks passed. total_elapsed={time.perf_counter()-t_all:.2f}s")


if __name__ == "__main__":
    main()
