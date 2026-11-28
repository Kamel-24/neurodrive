"""Traffic cars, spawn management, and the shared safe-path spawn check.

World convention: the player is fixed on screen, so a traffic car's screen y
changes by ``(player_speed - car_speed) * dt``. Cars spawn above the screen and
are removed after leaving it. All randomness comes from an injected numpy
Generator.
"""

from __future__ import annotations

import math
from collections.abc import Iterable, Sequence

import numpy as np
import pygame

from .config import (
    CAR_SHADOW_OFFSET,
    CAR_WINDOW_BOTTOM_OFFSET,
    CAR_WINDOW_HEIGHT,
    CAR_WINDOW_MARGIN_X,
    CAR_WINDOW_TOP,
    DT,
    LevelConfig,
    SCREEN_HEIGHT,
    SPAWN_HORIZON_STEPS,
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
    lanes: Sequence[int] | None = None,
) -> tuple[float, float, set[int]] | None:
    """Find a vertical band containing at least one object in every lane.

    Returns ``(band_top, band_bottom, blocked_lanes)`` or ``None``. Used as a
    last-resort runtime guard because relative traffic speeds can close a gap
    that was safe at spawn time.

    Candidate bands are generated from rect edges/centers so detection is
    translation-robust (not only rect-center bands).
    """
    if not rects:
        return None
    n = len(rects)
    if lanes is None:
        lanes_list = [road.get_lane_from_x(r.centerx) for r in rects]
    else:
        lanes_list = list(lanes)
    candidates: set[float] = set()
    for r in rects:
        candidates.add(float(r.top))
        candidates.add(float(r.bottom - band_height))
        candidates.add(float((r.top + r.bottom) / 2.0 - band_height / 2.0))
        candidates.add(float(r.top - band_height / 2.0))
        candidates.add(float(r.bottom - band_height / 2.0))
    nlanes = road.num_lanes
    for band_top in sorted(candidates):
        band_bottom = band_top + band_height
        blocked: set[int] = set()
        for i in range(n):
            other = rects[i]
            if other.bottom > band_top and other.top < band_bottom:
                blocked.add(lanes_list[i])
                if len(blocked) >= nlanes:
                    return band_top, band_bottom, blocked
    return None



def _existing_arrays(
    existing: Sequence[tuple[int, float, float, float, float, float]],
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    n = len(existing)
    if n == 0:
        return (
            np.empty(0, dtype=np.int32),
            np.empty(0, dtype=np.float32),
            np.empty(0, dtype=np.float32),
            np.empty(0, dtype=np.float32),
            np.empty(0, dtype=np.float32),
        )
    lanes = np.empty(n, dtype=np.int32)
    y0s = np.empty(n, dtype=np.float32)
    ws = np.empty(n, dtype=np.float32)
    hs = np.empty(n, dtype=np.float32)
    vs = np.empty(n, dtype=np.float32)
    for i, (lane, _x, y, w, h, v) in enumerate(existing):
        lanes[i] = int(lane)
        y0s[i] = float(y)
        ws[i] = float(w)
        hs[i] = float(h)
        vs[i] = float(v)
    return lanes, y0s, ws, hs, vs


def is_spawn_safe_predictive(
    road: Road,
    candidate: tuple[int, float, float, float, float, float],
    existing: Sequence[tuple[int, float, float, float, float, float]],
    min_gap: float,
    band_height: float,
    horizon_steps: int = SPAWN_HORIZON_STEPS,
    existing_arrays: tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray] | None = None,
    return_reason: bool = False,
):
    """Predictive spawn safety check, independent of player speed.

    State tuples are (lane, x, y, width, height, world_speed).
    Obstacles use speed 0. Uses reference frame player_speed=0:
    y(t) = y0 - world_speed * DT * t. Identical int-rect semantics to the
    stepwise reference.
    """
    cand_lane = int(candidate[0])
    cand_y0 = float(candidate[2])
    cand_w = float(candidate[3])
    cand_h = float(candidate[4])
    cand_v = float(candidate[5])

    if existing_arrays is None:
        lanes_e, y0s_e, ws_e, hs_e, vs_e = _existing_arrays(existing)
    else:
        lanes_e, y0s_e, ws_e, hs_e, vs_e = existing_arrays

    lanes = np.concatenate((np.array([cand_lane], dtype=np.int32), lanes_e))
    y0s = np.concatenate((np.array([cand_y0], dtype=np.float32), y0s_e))
    ws = np.concatenate((np.array([cand_w], dtype=np.float32), ws_e))
    hs = np.concatenate((np.array([cand_h], dtype=np.float32), hs_e))
    vs = np.concatenate((np.array([cand_v], dtype=np.float32), vs_e))

    n = lanes.shape[0]
    if n <= 1:
        return (True, "ok") if return_reason else True

    ts = np.arange(horizon_steps + 1, dtype=np.float32)
    # (T,n)
    yc = y0s[None, :] - vs[None, :] * np.float32(DT) * ts[:, None]
    top = np.floor(yc - hs[None, :] / 2.0).astype(np.int32)
    bottom = top + hs.astype(np.int32)[None, :]

    # (1) same-lane gap for candidate index 0.
    # Conservative 1px margin compensates for int-rect floor rounding when
    # mapping from the player-speed-independent reference frame back to
    # screen coordinates (player_speed * DT * t may be non-integer).
    same = lanes == cand_lane
    same[0] = False
    if np.any(same):
        ctop = top[:, 0:1]
        cbottom = bottom[:, 0:1]
        otop = top[:, same]
        obottom = bottom[:, same]
        gap = np.maximum(otop - cbottom, ctop - obottom)
        if np.any(gap < int(min_gap) + 1):
            return (False, "gap") if return_reason else False

    # (2) all lanes blocked in any band
    nlanes = road.num_lanes
    centery = (top.astype(np.float32) + bottom.astype(np.float32)) * np.float32(0.5)
    bh2 = np.float32(band_height * 0.5)
    bh = np.float32(band_height)
    cand_bt = np.stack(
        [
            centery - bh2,
            top.astype(np.float32) - bh2,
            bottom.astype(np.float32) - bh2,
            top.astype(np.float32),
            bottom.astype(np.float32) - bh,
        ],
        axis=2,
    )  # (T,n,5)
    cand_bb = cand_bt + bh
    bt = cand_bt.reshape(cand_bt.shape[0], -1, 1)
    bb = cand_bb.reshape(cand_bb.shape[0], -1, 1)
    tops = top[:, None, :]
    bottoms = bottom[:, None, :]
    # Conservative 1px margin for floor-shift invariance (see gap check above).
    intersects = (bottoms > (bt - 1)) & (tops < (bb + 1))  # (T,B,n)

    covered_all = np.ones(intersects.shape[:2], dtype=bool)
    for ln in range(nlanes):
        lm = (lanes == ln)[None, None, :]
        covered_all &= np.any(intersects & lm, axis=2)
        if not np.any(covered_all):
            return (True, "ok") if return_reason else True
    ok = not np.any(covered_all)
    return (ok, "ok" if ok else "band") if return_reason else ok


def is_spawn_safe_predictive_stepwise(
    road: Road,
    candidate: tuple[int, float, float, float, float, float],
    existing: Sequence[tuple[int, float, float, float, float, float]],
    min_gap: float,
    band_height: float,
    horizon_steps: int = SPAWN_HORIZON_STEPS,
    t_range: tuple[int, int] | None = None,
) -> bool:
    """Reference step-by-step implementation for tests only. Vectorized with numpy."""
    import numpy as np

    nlanes = road.num_lanes
    t0 = 0
    t1 = horizon_steps
    if t_range is not None:
        t0 = max(0, int(t_range[0]))
        t1 = min(horizon_steps, int(t_range[1]))

    lanes = [int(candidate[0])]
    y0s = [float(candidate[2])]
    ws = [float(candidate[3])]
    hs = [float(candidate[4])]
    vs = [float(candidate[5])]
    for lane, _x, y, w, h, v in existing:
        lanes.append(int(lane))
        y0s.append(float(y))
        ws.append(float(w))
        hs.append(float(h))
        vs.append(float(v))
    n = len(lanes)
    if n == 0:
        return True

    ts = np.arange(t0, t1 + 1, dtype=np.float32)
    if ts.size == 0:
        return True
    y0a = np.asarray(y0s, dtype=np.float32)
    va = np.asarray(vs, dtype=np.float32)
    ha = np.asarray(hs, dtype=np.float32)
    la = np.asarray(lanes, dtype=np.int32)

    yc = y0a[None, :] - va[None, :] * np.float32(DT) * ts[:, None]  # (T,n)
    top = np.floor(yc - ha[None, :] / 2.0).astype(np.int32)
    bottom = top + ha.astype(np.int32)[None, :]

    # same-lane gap for candidate (index 0)
    cand_lane = int(la[0])
    same = la == cand_lane
    same[0] = False
    if np.any(same):
        cand_top = top[:, 0:1]
        cand_bottom = bottom[:, 0:1]
        gap = np.maximum(top[:, same] - cand_bottom, cand_top - bottom[:, same])
        if np.any(gap < int(min_gap) + 1):
            return False

    # blocked band check: vectorized
    centery = (top.astype(np.float32) + bottom.astype(np.float32)) / 2.0
    bh2 = np.float32(band_height / 2.0)
    bh = np.float32(band_height)
    # candidate band tops (T,n,5)
    cand_bt = np.stack([
        centery - bh2,
        top.astype(np.float32) - bh2,
        bottom.astype(np.float32) - bh2,
        top.astype(np.float32),
        bottom.astype(np.float32) - bh,
    ], axis=2)
    cand_bb = cand_bt + bh
    # (T,B,1) vs (T,1,n)
    bt = cand_bt.reshape(cand_bt.shape[0], -1, 1)
    bb = cand_bb.reshape(cand_bb.shape[0], -1, 1)
    tops = top[:, None, :]
    bottoms = bottom[:, None, :]
    intersects = (bottoms > (bt - 1)) & (tops < (bb + 1))  # (T,B,n)
    # lane coverage per band
    lane_masks = [(la == ln)[None, None, :] for ln in range(nlanes)]
    covered_all = np.ones(intersects.shape[:2], dtype=bool)
    for lm in lane_masks:
        covered_all &= np.any(intersects & lm, axis=2)
        if not np.any(covered_all):
            break
    if np.any(covered_all):
        return False
    return True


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
        self.visible_removals = 0
        self.spawn_rejections = 0

    def reset(self, rng: np.random.Generator) -> None:
        """Clear traffic and attach a fresh seeded Generator."""
        self.rng = rng
        self.cars.clear()
        self._spawn_timer = 0
        self.visible_removals = 0
        self.spawn_rejections = 0

    def update(
        self,
        dt: float,
        player_speed: float,
        other_rects: Sequence[pygame.Rect] = (),
        other_obstacles: Sequence[object] = (),
    ) -> None:
        """Move traffic, remove off-screen cars, and spawn."""
        if not self.enabled:
            return

        for car in self.cars:
            car.update(dt, player_speed)
        self._remove_offscreen()

        if len(self.cars) < int(self.settings["max_cars"]):
            self._spawn_timer -= 1
            if self._spawn_timer <= 0:
                if self._try_spawn(other_rects, player_speed, other_obstacles=other_obstacles):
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
    def _remove_offscreen(self) -> None:
        keep: list[TrafficCar] = []
        for car in self.cars:
            rect = car.get_rect()
            if (
                rect.top <= SCREEN_HEIGHT + TRAFFIC_DESPAWN_MARGIN
                and rect.bottom >= -TRAFFIC_DESPAWN_MARGIN
            ):
                keep.append(car)
            elif rect.bottom > 0 and rect.top < SCREEN_HEIGHT:
                self.visible_removals += 1
        self.cars = keep

    def _try_spawn(
        self,
        other_rects: Sequence[pygame.Rect],
        player_speed: float,
        other_obstacles: Sequence[object] = (),
    ) -> bool:
        speed_low, speed_high = self.settings["speed_range"]
        if player_speed > TRAFFIC_MIN_APPROACH_SPEED:
            approach_ceiling = player_speed - TRAFFIC_MIN_APPROACH_SPEED
            if approach_ceiling > speed_low:
                speed_high = min(speed_high, approach_ceiling)

        # Build existing state once per spawn call.
        n = len(self.cars) + len(other_obstacles) + len(other_rects)
        lanes = np.empty(n, dtype=np.int32)
        y0s = np.empty(n, dtype=np.float32)
        ws = np.empty(n, dtype=np.float32)
        hs = np.empty(n, dtype=np.float32)
        vs = np.empty(n, dtype=np.float32)
        i = 0
        for car in self.cars:
            lanes[i] = car.lane
            y0s[i] = car.y
            ws[i] = car.width
            hs[i] = car.height
            vs[i] = car.speed
            i += 1
        for ob in other_obstacles:
            lanes[i] = ob.lane
            y0s[i] = ob.y
            ws[i] = ob.width
            hs[i] = ob.height
            vs[i] = 0.0
            i += 1
        for r in other_rects:
            lanes[i] = self.road.get_lane_from_x(r.centerx)
            y0s[i] = float(r.centery)
            ws[i] = float(r.width)
            hs[i] = float(r.height)
            vs[i] = 0.0
            i += 1
        existing_arrays = (lanes[:i], y0s[:i], ws[:i], hs[:i], vs[:i])

        for _ in range(SPAWN_MAX_ATTEMPTS):
            lane = int(self.rng.integers(0, self.road.num_lanes))
            is_truck = bool(self.rng.random() < self.settings["truck_probability"])
            width = TRUCK_WIDTH if is_truck else TRAFFIC_CAR_WIDTH
            height = TRUCK_HEIGHT if is_truck else TRAFFIC_CAR_HEIGHT
            speed = float(self.rng.uniform(speed_low, speed_high))
            if is_truck:
                speed *= self.settings["truck_speed_factor"]

            x = self.road.lane_center_x(lane)
            y = -height / 2.0 - TRAFFIC_SPAWN_MARGIN
            candidate = (lane, float(x), y, float(width), float(height), float(speed))
            if not is_spawn_safe_predictive(
                self.road,
                candidate,
                (),
                self.level["min_spawn_gap"],
                self.level["safe_band_height"],
                existing_arrays=existing_arrays,
            ):
                self.spawn_rejections += 1
                continue

            self.cars.append(
                TrafficCar(
                    lane=lane,
                    x=x,
                    y=y,
                    speed=speed,
                    width=width,
                    height=height,
                    vehicle_type="truck" if is_truck else "car",
                )
            )
            return True
        return False
