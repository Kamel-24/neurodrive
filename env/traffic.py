"""Traffic cars, spawn management, and the shared safe-path spawn check.

World convention: the player is fixed on screen, so a traffic car's screen y
changes by ``(player_speed - car_speed) * dt``. Cars spawn above the screen and
are removed after leaving it. All randomness comes from an injected numpy
Generator.
"""

from __future__ import annotations

from collections.abc import Iterable, Sequence

import numpy as np
import pygame

from .config import (
    CAR_SHADOW_OFFSET,
    CAR_WINDOW_BOTTOM_OFFSET,
    CAR_WINDOW_HEIGHT,
    CAR_WINDOW_MARGIN_X,
    CAR_WINDOW_TOP,
    LevelConfig,
    SCREEN_HEIGHT,
    SPAWN_MAX_ATTEMPTS,
    SPAWN_RETRY_STEPS,
    TRAFFIC_BORDER_RADIUS,
    TRAFFIC_CAR_COLOR,
    TRAFFIC_CAR_HEIGHT,
    TRAFFIC_CAR_WIDTH,
    TRAFFIC_DESPAWN_MARGIN,
    TRAFFIC_FOLLOW_GAP,
    TRAFFIC_MIN_APPROACH_SPEED,
    TRAFFIC_SHADOW_COLOR,
    TRAFFIC_SPAWN_MARGIN,
    TRAFFIC_TRUCK_COLOR,
    TRAFFIC_WINDOW_COLOR,
    TRUCK_HEIGHT,
    TRUCK_WIDTH,
)
from .road import Road


def is_spawn_safe(
    road: Road,
    lane: int,
    y: float,
    height: float,
    existing_rects: Iterable[pygame.Rect],
    min_gap: float,
    band_height: float,
) -> bool:
    """Return True if spawning in ``lane`` at ``y`` keeps a path open.

    The check rejects a spawn when:
    * the same lane has an object closer than ``min_gap``; or
    * the vertical band around the new object would contain objects in every
      lane. This is the central spawn-time safe-path rule.
    """
    if not 0 <= lane < road.num_lanes:
        return False

    new_top = y - height / 2.0
    new_bottom = y + height / 2.0
    band_top = y - band_height / 2.0
    band_bottom = y + band_height / 2.0
    blocked_lanes: set[int] = {lane}

    for rect in existing_rects:
        rect_lane = road.get_lane_from_x(rect.centerx)
        if rect_lane == lane:
            vertical_gap = max(rect.top - new_bottom, new_top - rect.bottom)
            if vertical_gap < min_gap:
                return False
        if rect.bottom > band_top and rect.top < band_bottom:
            blocked_lanes.add(rect_lane)
            if len(blocked_lanes) >= road.num_lanes:
                return False
    return True


def find_blocked_band(
    road: Road,
    rects: Sequence[pygame.Rect],
    band_height: float,
) -> tuple[float, float, set[int]] | None:
    """Find a vertical band containing at least one object in every lane.

    Returns ``(band_top, band_bottom, blocked_lanes)`` or ``None``. Used as a
    last-resort runtime guard because relative traffic speeds can close a gap
    that was safe at spawn time.
    """
    for rect in rects:
        band_top = rect.centery - band_height / 2.0
        band_bottom = rect.centery + band_height / 2.0
        blocked: set[int] = set()
        for other in rects:
            if other.bottom > band_top and other.top < band_bottom:
                blocked.add(road.get_lane_from_x(other.centerx))
                if len(blocked) >= road.num_lanes:
                    return band_top, band_bottom, blocked
    return None


def all_lanes_blocked(
    road: Road,
    rects: Sequence[pygame.Rect],
    band_height: float,
) -> bool:
    """Convenience wrapper around ``find_blocked_band``."""
    return find_blocked_band(road, rects, band_height) is not None


class TrafficCar:
    """One moving car or truck in a lane."""

    def __init__(
        self,
        lane: int,
        x: float,
        y: float,
        speed: float,
        width: int,
        height: int,
        vehicle_type: str,
    ) -> None:
        self.lane = lane
        self.x = x
        self.y = y
        self.speed = speed
        self.width = width
        self.height = height
        self.vehicle_type = vehicle_type

    def update(self, dt: float, player_speed: float) -> None:
        """Move relative to the fixed player position."""
        self.y += (player_speed - self.speed) * dt

    def get_rect(self) -> pygame.Rect:
        """Return the traffic car's collision rectangle."""
        return pygame.Rect(
            round(self.x - self.width / 2),
            round(self.y - self.height / 2),
            self.width,
            self.height,
        )

    def draw(self, surface: pygame.Surface) -> None:
        """Render the car or truck."""
        rect = self.get_rect()
        body_color = (
            TRAFFIC_TRUCK_COLOR
            if self.vehicle_type == "truck"
            else TRAFFIC_CAR_COLOR
        )
        pygame.draw.rect(
            surface,
            TRAFFIC_SHADOW_COLOR,
            rect.move(*CAR_SHADOW_OFFSET),
            border_radius=TRAFFIC_BORDER_RADIUS,
        )
        pygame.draw.rect(
            surface, body_color, rect, border_radius=TRAFFIC_BORDER_RADIUS
        )

        window_width = rect.width - 2 * CAR_WINDOW_MARGIN_X
        windshield = pygame.Rect(
            rect.x + CAR_WINDOW_MARGIN_X,
            rect.y + CAR_WINDOW_TOP,
            window_width,
            CAR_WINDOW_HEIGHT,
        )
        rear_window = pygame.Rect(
            rect.x + CAR_WINDOW_MARGIN_X,
            rect.bottom - CAR_WINDOW_BOTTOM_OFFSET - CAR_WINDOW_HEIGHT,
            window_width,
            CAR_WINDOW_HEIGHT,
        )
        pygame.draw.rect(
            surface,
            TRAFFIC_WINDOW_COLOR,
            windshield,
            border_radius=TRAFFIC_BORDER_RADIUS // 2,
        )
        pygame.draw.rect(
            surface,
            TRAFFIC_WINDOW_COLOR,
            rear_window,
            border_radius=TRAFFIC_BORDER_RADIUS // 2,
        )


class TrafficManager:
    """Spawn, move, and follow traffic cars for one level."""

    def __init__(
        self,
        road: Road,
        level: LevelConfig,
        rng: np.random.Generator | None = None,
    ) -> None:
        self.road = road
        self.level = level
        self.settings = level["traffic"]
        self.enabled = bool(self.settings["enabled"])
        self.cars: list[TrafficCar] = []
        self.rng = rng if rng is not None else np.random.default_rng()
        self._spawn_timer = 0

    def reset(self, rng: np.random.Generator) -> None:
        """Clear traffic and attach a fresh seeded Generator."""
        self.rng = rng
        self.cars.clear()
        self._spawn_timer = 0

    def update(
        self,
        dt: float,
        player_speed: float,
        other_rects: Sequence[pygame.Rect] = (),
    ) -> None:
        """Move traffic, apply following, remove off-screen cars, and spawn."""
        if not self.enabled:
            return

        for car in self.cars:
            car.update(dt, player_speed)
        self._apply_following()
        self._remove_offscreen()

        if len(self.cars) < int(self.settings["max_cars"]):
            self._spawn_timer -= 1
            if self._spawn_timer <= 0:
                if self._try_spawn(other_rects, player_speed):
                    low, high = self.settings["spawn_interval_steps"]
                    self._spawn_timer = int(self.rng.integers(low, high + 1))
                else:
                    self._spawn_timer = SPAWN_RETRY_STEPS
        else:
            self._spawn_timer = 0

    def get_rects(self) -> list[pygame.Rect]:
        """Return collision rectangles for all traffic cars."""
        return [car.get_rect() for car in self.cars]

    def remove_car(self, car: TrafficCar) -> None:
        """Remove a car (used by the runtime safe-path guard)."""
        if car in self.cars:
            self.cars.remove(car)

    def draw(self, surface: pygame.Surface) -> None:
        """Render all traffic cars."""
        for car in self.cars:
            car.draw(surface)

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------
    def _apply_following(self) -> None:
        """Prevent a faster car from driving through a slower one in its lane."""
        for lane in range(self.road.num_lanes):
            lane_cars = sorted(
                (car for car in self.cars if car.lane == lane),
                key=lambda car: car.y,
            )
            for index in range(1, len(lane_cars)):
                ahead = lane_cars[index - 1]
                behind = lane_cars[index]
                gap = behind.get_rect().top - ahead.get_rect().bottom
                if gap < TRAFFIC_FOLLOW_GAP:
                    behind.speed = min(behind.speed, ahead.speed)
                    if gap < 0.0:
                        behind.y = (
                            ahead.y
                            + ahead.height / 2.0
                            + TRAFFIC_FOLLOW_GAP
                            + behind.height / 2.0
                        )

    def _remove_offscreen(self) -> None:
        keep: list[TrafficCar] = []
        for car in self.cars:
            rect = car.get_rect()
            if (
                rect.top <= SCREEN_HEIGHT + TRAFFIC_DESPAWN_MARGIN
                and rect.bottom >= -TRAFFIC_DESPAWN_MARGIN
            ):
                keep.append(car)
        self.cars = keep

    def _try_spawn(
        self,
        other_rects: Sequence[pygame.Rect],
        player_speed: float,
    ) -> bool:
        external = list(other_rects)
        speed_low, speed_high = self.settings["speed_range"]
        if player_speed > TRAFFIC_MIN_APPROACH_SPEED:
            approach_ceiling = player_speed - TRAFFIC_MIN_APPROACH_SPEED
            if approach_ceiling > speed_low:
                speed_high = min(speed_high, approach_ceiling)
            # If the player is crawling, keep normal world speeds so traffic can
            # still spawn; those cars will move down-screen naturally.

        for _ in range(SPAWN_MAX_ATTEMPTS):
            lane = int(self.rng.integers(0, self.road.num_lanes))
            is_truck = bool(self.rng.random() < self.settings["truck_probability"])
            width = TRUCK_WIDTH if is_truck else TRAFFIC_CAR_WIDTH
            height = TRUCK_HEIGHT if is_truck else TRAFFIC_CAR_HEIGHT
            speed = float(self.rng.uniform(speed_low, speed_high))
            if is_truck:
                speed *= self.settings["truck_speed_factor"]

            y = -height / 2.0 - TRAFFIC_SPAWN_MARGIN
            existing = self.get_rects() + external
            if not is_spawn_safe(
                self.road,
                lane,
                y,
                height,
                existing,
                self.level["min_spawn_gap"],
                self.level["safe_band_height"],
            ):
                continue

            self.cars.append(
                TrafficCar(
                    lane=lane,
                    x=self.road.lane_center_x(lane),
                    y=y,
                    speed=speed,
                    width=width,
                    height=height,
                    vehicle_type="truck" if is_truck else "car",
                )
            )
            return True
        return False
