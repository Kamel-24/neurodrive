"""Part 2 acceptance tests for NeuroDrive.

Run from the project root:

    python test_part2.py

Covers level flags, long random runs, determinism, the safe-path invariant,
traffic-light cycling, red-light violations, and stopped-properly detection.
No window is created.
"""

from __future__ import annotations

import os

os.environ.setdefault("SDL_VIDEODRIVER", "dummy")
os.environ.setdefault("SDL_AUDIODRIVER", "dummy")

import numpy as np
import pygame

from env.config import (
    DT,
    LEVELS,
    NUM_ACTIONS,
    SPEED_BRAKE,
    STEER_STAY,
)
from env.game_core import Simulation
from env.road import Road
from env.traffic import all_lanes_blocked
from env.traffic_light import TrafficLight

LONG_RUN_STEPS = 20_000
DETERMINISM_STEPS = 800
SAFE_PATH_STEPS = 20_000


def _front(sim: Simulation) -> float:
    """Player's front bumper y in screen space."""
    return sim.car.y - sim.car.height / 2.0


def _snapshot(sim: Simulation) -> tuple:
    """Serialisable world snapshot used for determinism checks."""
    return (
        tuple(
            (
                car.vehicle_type,
                car.lane,
                round(car.x, 4),
                round(car.y, 4),
                round(car.speed, 4),
            )
            for car in sim.traffic.cars
        ),
        tuple(
            (
                obstacle.obstacle_type,
                obstacle.lane,
                round(obstacle.x, 4),
                round(obstacle.y, 4),
            )
            for obstacle in sim.obstacle_manager.obstacles
        ),
        sim.traffic_light.state,
        round(sim.traffic_light.stop_line_y, 4),
        sim.traffic_light.active,
        round(sim.car.x, 4),
        round(sim.car.speed, 4),
        round(sim.road.scroll_offset, 4),
        round(sim.distance, 4),
    )


def test_level_flags() -> None:
    """Easy: traffic only. Medium: + obstacles. Hard: + traffic light."""
    expected = {
        "easy": (True, False, False),
        "medium": (True, True, False),
        "hard": (True, True, True),
    }
    for name, (traffic, obstacles, light) in expected.items():
        sim = Simulation(render_mode=None, seed=0, level=name)
        assert sim.traffic.enabled is traffic, name
        assert sim.obstacle_manager.enabled is obstacles, name
        assert sim.traffic_light.enabled is light, name
        cfg = LEVELS[name]
        assert cfg["traffic"]["enabled"] is traffic
        assert cfg["obstacles"]["enabled"] is obstacles
        assert cfg["traffic_light"]["enabled"] is light
        assert cfg["min_spawn_gap"] > 0
        assert cfg["safe_band_height"] > 0
        sim.close()
    print("level flags: ok")


def test_long_random_runs() -> None:
    """20k random actions per level must never crash and must keep info valid."""
    required_keys = {
        "collision",
        "off_road",
        "distance",
        "speed",
        "lane",
        "target_lane",
        "done",
        "red_violation",
        "light",
        "stopped_properly",
    }
    for name in LEVELS:
        sim = Simulation(render_mode=None, seed=101, level=name)
        rng = np.random.default_rng(202)
        resets = 0
        for _ in range(LONG_RUN_STEPS):
            info = sim.step(int(rng.integers(0, NUM_ACTIONS)))
            assert required_keys <= set(info), info
            assert info["light"] in ("green", "yellow", "red", "none")
            assert isinstance(info["red_violation"], bool)
            if info["done"]:
                sim.reset()
                resets += 1
        sim.close()
        print(f"long random run ({name}): ok, {resets} resets")


def _run_deterministic(seed: int, steps: int) -> tuple:
    sim = Simulation(render_mode=None, seed=seed, level="hard")
    rng = np.random.default_rng(7)
    for _ in range(steps):
        info = sim.step(int(rng.integers(0, NUM_ACTIONS)))
        if info["done"]:
            sim.reset()
    snap = _snapshot(sim)
    sim.close()
    return snap


def test_determinism() -> None:
    """Same seed => identical world; different seed => different world."""
    first = _run_deterministic(123, DETERMINISM_STEPS)
    second = _run_deterministic(123, DETERMINISM_STEPS)
    other = _run_deterministic(124, DETERMINISM_STEPS)
    assert first == second, "same seed produced different worlds"
    assert first != other, "different seeds produced identical worlds"
    print("determinism: ok")


def test_safe_path() -> None:
    """No vertical band may have every lane blocked on Medium/Hard."""
    for name in ("medium", "hard"):
        sim = Simulation(render_mode=None, seed=303, level=name)
        band = sim.level["safe_band_height"]
        resets = 0
        max_traffic = 0
        for step in range(SAFE_PATH_STEPS):
            info = sim.step(5)  # steer stay + accelerate keeps traffic flowing
            if info["done"]:
                sim.reset()
                resets += 1
            rects = sim.get_all_obstacle_rects()
            max_traffic = max(max_traffic, len(sim.traffic.cars))
            assert not all_lanes_blocked(sim.road, rects, band), (
                f"{name}: all lanes blocked at step {step}"
            )
        assert max_traffic > 0, f"{name}: no traffic ever spawned"
        sim.close()
        print(
            f"safe path ({name}): ok, {resets} resets, "
            f"max traffic {max_traffic}, removals {sim.safe_path_removals}"
        )


def test_light_cycle() -> None:
    """GREEN -> YELLOW -> RED -> GREEN with the configured step durations."""
    settings = LEVELS["hard"]["traffic_light"]
    road = Road()
    light = TrafficLight(road, LEVELS["hard"], np.random.default_rng(1))
    front = 580.0 - 52.0
    assert light.state == "green" and light.has_active_light

    transitions: list[tuple[int, str, str]] = []
    last = light.state
    for step in range(1, 800):
        light.update(DT, 0.0, front)  # player stopped: stop line never moves
        if light.state != last:
            transitions.append((step, last, light.state))
            last = light.state

    assert transitions[0] == (settings["green_steps"], "green", "yellow"), transitions
    assert transitions[1][0] - transitions[0][0] == settings["yellow_steps"]
    assert transitions[1][1:] == ("yellow", "red")
    assert transitions[2][0] - transitions[1][0] == settings["red_steps"]
    assert transitions[2][1:] == ("red", "green")
    print("light cycle: ok", transitions[:3])


def test_red_violation_once() -> None:
    """Crossing on red reports red_violation exactly once; green reports none."""
    road = Road()
    front = 580.0 - 52.0

    light = TrafficLight(road, LEVELS["hard"], np.random.default_rng(2))
    light.state = "red"
    light._state_elapsed_steps = 0
    light._stopped_this_red = False
    light.passed_line = False
    light.stop_line_y = front - 1.0

    pulses = 0
    for _ in range(10):
        light.update(DT, 120.0, front)
        if light.red_violation:
            pulses += 1
    assert light.passed_line is True
    assert pulses == 1, f"expected one red violation pulse, got {pulses}"

    green = TrafficLight(road, LEVELS["hard"], np.random.default_rng(2))
    green.state = "green"
    green._state_elapsed_steps = 0
    green.passed_line = False
    green.stop_line_y = front - 1.0
    green.update(DT, 120.0, front)
    assert green.passed_line is True
    assert green.red_violation is False
    print("red violation: ok")


def test_stopped_properly_once() -> None:
    """Stopping before the line on red pulses stopped_properly once per phase."""
    road = Road()
    front = 580.0 - 52.0
    light = TrafficLight(road, LEVELS["hard"], np.random.default_rng(3))
    light.state = "red"
    light._state_elapsed_steps = 0
    light._stopped_this_red = False
    light.passed_line = False
    light.stop_line_y = front - 100.0  # stop line still ahead of the player

    light.update(DT, 0.0, front)
    assert light.stopped_properly is True
    assert light.has_stopped_for_red is True

    for _ in range(20):
        light.update(DT, 0.0, front)
        assert light.stopped_properly is False
    assert light.has_stopped_for_red is True

    # A fresh red phase may award the signal again.
    light._stopped_this_red = False
    light.has_stopped_for_red = False
    light.update(DT, 0.0, front)
    assert light.stopped_properly is True
    print("stopped properly: ok")


def test_disabled_light() -> None:
    """Easy/Medium expose a neutral light and normalised distance 1.0."""
    for name in ("easy", "medium"):
        sim = Simulation(render_mode=None, seed=4, level=name)
        light = sim.traffic_light
        assert light.light == "none"
        assert light.light_value == 0.0
        assert light.red_violation is False
        assert light.normalized_stop_distance(_front(sim)) == 1.0
        assert light.distance_to_stop_line(_front(sim)) == 0.0
        info = sim.step(5)
        assert info["light"] == "none"
        assert info["red_violation"] is False
        sim.close()
    print("disabled light: ok")


def test_simulation_red_violation() -> None:
    """The integrated Simulation surfaces a single red-light violation."""
    sim = Simulation(render_mode=None, seed=5, level="hard")
    light = sim.traffic_light
    light.state = "red"
    light._state_elapsed_steps = 0
    light._stopped_this_red = False
    light.passed_line = False
    light.stop_line_y = _front(sim) - 1.0

    info = sim.step(5)
    assert info["red_violation"] is True
    assert info["light"] == "red"
    info = sim.step(5)
    assert info["red_violation"] is False
    sim.close()
    print("simulation red violation: ok")


def test_manager_rects() -> None:
    """Managers and the light expose what Part 3 raycasts need."""
    sim = Simulation(render_mode=None, seed=6, level="hard")
    for _ in range(120):
        sim.step(5)
    for rect in sim.traffic.get_rects():
        assert isinstance(rect, pygame.Rect)
    for rect in sim.obstacle_manager.get_rects():
        assert isinstance(rect, pygame.Rect)
    combined = sim.get_all_obstacle_rects()
    assert len(combined) == (
        len(sim.traffic.get_rects())
        + len(sim.obstacle_manager.get_rects())
        + len(sim.obstacles)
    )
    assert sim.traffic_light.light_value in (0.0, 0.5, 1.0)
    sim.close()
    print("manager rects: ok")


def main() -> None:
    pygame.init()
    try:
        test_level_flags()
        test_manager_rects()
        test_light_cycle()
        test_red_violation_once()
        test_stopped_properly_once()
        test_disabled_light()
        test_simulation_red_violation()
        test_determinism()
        test_long_random_runs()
        test_safe_path()
    finally:
        pygame.quit()
    print("\nAll Part 2 tests passed.")


if __name__ == "__main__":
    main()
