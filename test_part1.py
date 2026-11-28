"""Part 1 regression tests: Road, Car, collision, Simulation basics."""

from __future__ import annotations

import os

os.environ.setdefault("SDL_VIDEODRIVER", "dummy")
os.environ.setdefault("SDL_AUDIODRIVER", "dummy")

import pygame

from env.car import Car, check_collision, decode_action
from env.config import (
    CAR_WIDTH, CAR_HEIGHT, DT, LANE_CHANGE_SPEED, LANE_WIDTH, MAX_SPEED, MIN_SPEED,
    NUM_LANES, PLAYER_Y,
)
from env.game_core import Simulation
from env.road import Road


def test_road_geometry():
    road = Road()
    assert road.num_lanes == NUM_LANES
    assert abs(road.road_right_x() - road.road_left_x() - NUM_LANES*LANE_WIDTH) < 1e-6
    centers = [road.lane_center_x(i) for i in range(road.num_lanes)]
    for i in range(1, len(centers)):
        assert abs((centers[i] - centers[i-1]) - LANE_WIDTH) < 1e-6
    # get_lane_from_x clamps
    assert road.get_lane_from_x(-1000) == 0
    assert road.get_lane_from_x(10000) == road.num_lanes - 1
    for i in range(road.num_lanes):
        assert road.get_lane_from_x(centers[i]) == i
    # is_off_road
    inside = pygame.Rect(int(centers[1]-CAR_WIDTH/2), int(PLAYER_Y-CAR_HEIGHT/2), CAR_WIDTH, CAR_HEIGHT)
    assert not road.is_off_road(inside)
    left_out = pygame.Rect(int(road.road_left_x() - 10), int(PLAYER_Y), CAR_WIDTH, CAR_HEIGHT)
    right_out = pygame.Rect(int(road.road_right_x() - 5), int(PLAYER_Y), CAR_WIDTH, CAR_HEIGHT)
    assert road.is_off_road(left_out)
    assert road.is_off_road(right_out)
    print("PASS road_geometry")


def test_car_lane_change_smooth():
    road = Road()
    car = Car(road, lane=1)
    assert car.current_lane == 1 and car.target_lane == 1
    car.apply_action(2, 1)  # steer right, hold
    assert car.target_lane == 2
    assert car.is_changing_lane
    prev_x = car.x
    steps = 0
    while car.is_changing_lane and steps < 1000:
        car.apply_action(0, 1)  # steer left ignored while changing
        assert car.target_lane == 2
        car.update(DT)
        # no teleport: bounded by LANE_CHANGE_SPEED * DT
        assert abs(car.x - prev_x) <= LANE_CHANGE_SPEED * DT + 1e-6
        prev_x = car.x
        steps += 1
    assert not car.is_changing_lane
    assert car.current_lane == 2
    assert steps > 1
    assert abs(car.x - road.lane_center_x(2)) < 1e-6
    print(f"PASS car_lane_change_smooth steps={steps}")


def test_car_speed_clamped():
    road = Road()
    car = Car(road, lane=1)
    for _ in range(10000):
        car.apply_action(1, 2)
        car.update(DT)
    assert MIN_SPEED - 1e-6 <= car.speed <= MAX_SPEED + 1e-6
    assert abs(car.speed - MAX_SPEED) < 1e-3
    for _ in range(10000):
        car.apply_action(1, 0)
        car.update(DT)
    assert MIN_SPEED - 1e-6 <= car.speed <= MAX_SPEED + 1e-6
    assert abs(car.speed - MIN_SPEED) < 1e-3
    print("PASS car_speed_clamped")


def test_decode_action_all():
    expected = [(0,0),(0,1),(0,2),(1,0),(1,1),(1,2),(2,0),(2,1),(2,2)]
    for a, exp in enumerate(expected):
        assert decode_action(a) == exp
        assert Car.decode_action(a) == exp
    for bad in [-1, 9, 1.5, "x"]:
        try:
            decode_action(bad)  # type: ignore
            assert False, f"should have raised for {bad}"
        except Exception:
            pass
    print("PASS decode_action_all")


def test_collision_helper():
    a = pygame.Rect(0,0,10,10)
    b = pygame.Rect(5,5,10,10)  # overlap
    c = pygame.Rect(10,0,10,10) # touching edge - colliderect is False for edge touch in pygame? check
    d = pygame.Rect(20,0,10,10) # apart
    assert check_collision(a, [b]) is True
    assert check_collision(a, [d]) is False
    # touching: pygame.colliderect returns False for touching edges
    touch = check_collision(a, [c])
    print(f"touching_colliderect={touch}")
    assert check_collision(a, []) is False
    print("PASS collision_helper")


def test_simulation_determinism_and_offroad():
    s1 = Simulation(render_mode=None, seed=123, level="easy")
    s2 = Simulation(render_mode=None, seed=123, level="easy")
    i1 = s1.reset(seed=123)
    i2 = s2.reset(seed=123)
    assert i1 == i2
    for t in range(200):
        a = t % 9
        r1 = s1.step(a)
        r2 = s2.step(a)
        assert r1 == r2
    s1.close(); s2.close()

    # off_road ends episode
    sim = Simulation(render_mode=None, seed=0, level="easy")
    sim.reset(seed=0)
    sim.car.x = sim.road.road_left_x() - 100  # force off road
    info = sim.step(1)  # hold
    assert info["off_road"] is True
    assert info["done"] is True
    sim.close()
    print("PASS simulation_determinism_and_offroad")


def main():
    test_road_geometry()
    test_car_lane_change_smooth()
    test_car_speed_clamped()
    test_decode_action_all()
    test_collision_helper()
    test_simulation_determinism_and_offroad()
    print("All Part 1 tests passed")


if __name__ == "__main__":
    main()
