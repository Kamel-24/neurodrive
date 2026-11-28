"""Regression test: no visible popping/teleporting, no speed changes, no blocked bands."""

from __future__ import annotations

import argparse
import os
import random
import time

os.environ.setdefault("SDL_VIDEODRIVER", "dummy")
os.environ.setdefault("SDL_AUDIODRIVER", "dummy")

import pygame

from env.config import DT, SCREEN_HEIGHT, TRAFFIC_CAR_WIDTH, TRAFFIC_CAR_HEIGHT, TRUCK_WIDTH, TRUCK_HEIGHT
from env.game_core import Simulation
from env.road import Road
from env.traffic import find_blocked_band, is_spawn_safe_predictive, is_spawn_safe_predictive_stepwise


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
    p.add_argument("--seeds", type=int, default=None, help="Number of seeds (0..N-1)")
    p.add_argument("--seed", type=int, action="append", dest="seed_list", default=None,
                   help="Specific seed value (repeatable)")
    p.add_argument("--levels", nargs="+", default=["medium", "hard"])
    p.add_argument("--policies", nargs="+", default=list(POLICIES.keys()))
    return p.parse_args()


def test_predictive_identical() -> None:
    road = Road()
    rng = random.Random(0)
    mismatches = 0
    t0 = time.perf_counter()

    def check(cand, existing, min_gap, band_h):
        nonlocal mismatches
        a = is_spawn_safe_predictive(road, cand, existing, min_gap, band_h)
        b = is_spawn_safe_predictive_stepwise(road, cand, existing, min_gap, band_h)
        if a != b:
            mismatches += 1

    # Edge cases
    for v in [0.0, 50.0, 100.0, 150.0]:
        for cv in [0.0, 50.0, 100.0, 100.0001, 150.0]:
            check((1, 480.0, -190.0, 58.0, 100.0, cv), [(1, 480.0, 100.0, 58.0, 100.0, v)], 180.0, 180.0)
            check((1, 480.0, -190.0, 58.0, 100.0, cv), [(1, 480.0, 100.0, 58.0, 100.0, v)], 220.0, 220.0)
    # exact/near gap, obstacles speed 0, trucks
    check((1, 480.0, -190.0, 58.0, 100.0, 80.0), [(1, 480.0, 90.0, 58.0, 100.0, 80.0)], 180.0, 180.0)
    check((1, 480.0, -190.0, 72.0, 156.0, 60.0), [(1, 480.0, 120.0, 64.0, 64.0, 0.0)], 200.0, 200.0)

    for _ in range(20000):
        n_existing = rng.randint(0, 8)
        existing = []
        for _ in range(n_existing):
            lane = rng.randrange(3)
            if rng.random() < 0.35:
                w, h = rng.choice([(64.0, 64.0), (48.0, 48.0), (58.0, 100.0)])
                v = 0.0
            else:
                is_truck = rng.random() < 0.25
                w = TRUCK_WIDTH if is_truck else TRAFFIC_CAR_WIDTH
                h = TRUCK_HEIGHT if is_truck else TRAFFIC_CAR_HEIGHT
                v = rng.choice([0.0, rng.uniform(0, 220), 100.0, 99.9999])
            x = road.lane_center_x(lane)
            y = rng.uniform(-400, 1200)
            existing.append((lane, float(x), float(y), float(w), float(h), float(v)))
        lane = rng.randrange(3)
        is_truck = rng.random() < 0.25
        w = TRUCK_WIDTH if is_truck else TRAFFIC_CAR_WIDTH
        h = TRUCK_HEIGHT if is_truck else TRAFFIC_CAR_HEIGHT
        x = road.lane_center_x(lane)
        y = -h / 2.0 - 140.0
        v = rng.choice([0.0, rng.uniform(0, 220), 100.0, 100.0001])
        cand = (lane, float(x), float(y), float(w), float(h), float(v))
        min_gap = rng.choice([160.0, 180.0, 200.0, 220.0])
        band_h = rng.choice([160.0, 180.0, 200.0, 220.0])
        check(cand, existing, min_gap, band_h)

    elapsed = time.perf_counter() - t0
    print(f"predictive_identical: mismatches={mismatches} elapsed={elapsed:.2f}s")
    assert mismatches == 0


def main() -> None:
    args = parse_args()
    if args.full:
        steps = args.steps or 20000
        seed_count = args.seeds or 5
    else:
        # quick default
        steps = args.steps or 3000
        seed_count = args.seeds or 2
    seeds = args.seed_list if args.seed_list else list(range(seed_count))
    levels = args.levels
    policies = args.policies

    t_test = time.perf_counter()
    test_predictive_identical()

    max_jump = 0.0
    max_jump_info = None
    total_spawn_rejections = 0
    total_guard_fires = 0
    failures: list[str] = []
    tol = 1e-3

    for level in levels:
        for name in policies:
            cls = POLICIES[name]
            for seed in seeds:
                case_t0 = time.perf_counter()
                sim = Simulation(render_mode=None, seed=seed, level=level)
                info = sim.reset(seed=seed)
                pol = cls()
                prev_speeds: dict[int, tuple[float, object]] = {}
                for step in range(steps):
                    traffic_before = {
                        id(c): (c, c.y, c.speed, c.get_rect().copy(), c.lane)
                        for c in sim.traffic.cars
                    }
                    obs_before = {
                        id(o): (o, o.y, o.get_rect().copy(), o.lane)
                        for o in sim.obstacle_manager.obstacles
                    }

                    action = pol.action(step, info, sim)
                    info = sim.step(action)
                    player_speed = float(info["speed"])

                    current_by_id = {id(c): c for c in sim.traffic.cars}
                    for cid in list(prev_speeds.keys()):
                        cur = current_by_id.get(cid)
                        if cur is None or cur is not prev_speeds[cid][1]:
                            del prev_speeds[cid]
                    for c in sim.traffic.cars:
                        cid = id(c)
                        if cid in prev_speeds:
                            prev_spd, prev_obj = prev_speeds[cid]
                            if prev_obj is c and abs(c.speed - prev_spd) > tol:
                                failures.append(
                                    f"Traffic speed changed: level={level} {name} seed={seed} step={step} "
                                    f"before={prev_spd} after={c.speed}"
                                )
                        prev_speeds[cid] = (c.speed, c)
                        if cid in traffic_before:
                            prev_obj_t, y0, spd0, rect0, _lane = traffic_before[cid]
                            if prev_obj_t is c:
                                expected_dy = (player_speed - spd0) * DT
                                actual_dy = c.y - y0
                                err = abs(actual_dy - expected_dy)
                                if err > max_jump:
                                    max_jump = err
                                    max_jump_info = (level, name, seed, step, cid, err, expected_dy, actual_dy,
                                                     str(rect0), str(c.get_rect()), c.lane, c.vehicle_type,
                                                     spd0, c.speed, visible(rect0), visible(c.get_rect()))
                                if (visible(rect0) or visible(c.get_rect())) and err > 0.5:
                                    failures.append(
                                        f"Traffic pop/jump: level={level} {name} seed={seed} step={step} "
                                        f"err={err} expected_dy={expected_dy} actual_dy={actual_dy} "
                                        f"prev={rect0} curr={c.get_rect()} lane={c.lane} type={c.vehicle_type}"
                                    )

                    for o in sim.obstacle_manager.obstacles:
                        oid = id(o)
                        if oid in obs_before:
                            prev_obj_o, y0, rect0, _lane = obs_before[oid]
                            if prev_obj_o is o:
                                expected_dy = player_speed * DT
                                actual_dy = o.y - y0
                                err = abs(actual_dy - expected_dy)
                                if err > max_jump:
                                    max_jump = err
                                    max_jump_info = (level, name, seed, step, oid, err, expected_dy, actual_dy,
                                                     str(rect0), str(o.get_rect()), o.lane, o.obstacle_type,
                                                     0.0, 0.0, visible(rect0), visible(o.get_rect()))
                                if (visible(rect0) or visible(o.get_rect())) and err > 0.5:
                                    failures.append(
                                        f"Obstacle pop/jump: level={level} {name} seed={seed} step={step} "
                                        f"err={err} expected_dy={expected_dy} actual_dy={actual_dy} "
                                        f"prev={rect0} curr={o.get_rect()} lane={o.lane} type={o.obstacle_type}"
                                    )

                    if sim.visible_safe_path_removals != 0:
                        failures.append(
                            f"Visible safe-path removals: level={level} {name} seed={seed} step={step} "
                            f"count={sim.visible_safe_path_removals}"
                        )
                    after_traffic = {id(c): c for c in sim.traffic.cars}
                    after_obs = {id(o): o for o in sim.obstacle_manager.obstacles}
                    for cid, (prev_obj_t, _y0, _s0, rect0, _l) in traffic_before.items():
                        cur = after_traffic.get(cid)
                        if cur is not prev_obj_t and visible(rect0):
                            failures.append(f"Visible traffic disappeared: {level} {name} {seed} {step} {rect0}")
                    for oid, (prev_obj_o, _y0, rect0, _l) in obs_before.items():
                        cur = after_obs.get(oid)
                        if cur is not prev_obj_o and visible(rect0):
                            failures.append(f"Visible obstacle disappeared: {level} {name} {seed} {step} {rect0}")

                    rects = sim.get_all_obstacle_rects()
                    band = find_blocked_band(sim.road, rects, sim.level["safe_band_height"])
                    if band is not None:
                        failures.append(
                            f"Blocked band: level={level} {name} seed={seed} step={step} band={band}"
                        )

                    if info["done"]:
                        total_spawn_rejections += sim.traffic.spawn_rejections + sim.obstacle_manager.spawn_rejections
                        total_guard_fires += sim.safe_path_removals
                        sim.reset()
                        prev_speeds.clear()

                total_spawn_rejections += sim.traffic.spawn_rejections + sim.obstacle_manager.spawn_rejections
                total_guard_fires += sim.safe_path_removals
                elapsed = time.perf_counter() - case_t0
                print(f"PASS {level} {name} seed={seed} steps={steps} elapsed={elapsed:.2f}s")
                sim.close()

    print(f"max_jump={max_jump} info={max_jump_info}")
    print(f"total_spawn_rejections={total_spawn_rejections}")
    print(f"total_guard_fires={total_guard_fires}")
    print(f"total_elapsed={time.perf_counter()-t_test:.2f}s")
    if failures:
        print(f"FAILURES={len(failures)}")
        for f in failures:
            print(f"FAIL: {f}")
        raise SystemExit(1)


if __name__ == "__main__":
    main()
