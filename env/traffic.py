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
    candidates: set[float] = set()
    for r in rects:
        candidates.add(float(r.top))
        candidates.add(float(r.bottom - band_height))
        candidates.add(float(r.centery - band_height / 2.0))
        candidates.add(float(r.top - band_height / 2.0))
        candidates.add(float(r.bottom - band_height / 2.0))
    for band_top in candidates:
        band_bottom = band_top + band_height
        blocked: set[int] = set()
        for other in rects:
            if other.bottom > band_top and other.top < band_bottom:
                blocked.add(road.get_lane_from_x(other.centerx))
                if len(blocked) >= road.num_lanes:
                    return band_top, band_bottom, blocked
    return None



def _linear_interval(a0: float, slope: float, lo: float, hi: float, t_max: float) -> tuple[float, float] | None:
    """Return [t0,t1] intersection with [0,t_max] where a0 + slope*t in (lo,hi)."""
    # want lo < a0 + slope*t < hi
    if abs(slope) < 1e-12:
        if lo < a0 < hi:
            return (0.0, t_max)
        return None
    # slope*t > lo-a0, slope*t < hi-a0
    if slope > 0:
        t0 = (lo - a0) / slope
        t1 = (hi - a0) / slope
    else:
        t0 = (hi - a0) / slope
        t1 = (lo - a0) / slope
    t0 = max(0.0, t0)
    t1 = min(t_max, t1)
    if t1 - t0 > 1e-12:
        return (t0, t1)
    return None


def _merge_intervals(intervals: list[tuple[float, float]]) -> list[tuple[float, float]]:
    if not intervals:
        return []
    intervals.sort()
    merged = [intervals[0]]
    for s, e in intervals[1:]:
        ps, pe = merged[-1]
        if s <= pe + 1e-12:
            merged[-1] = (ps, max(pe, e))
        else:
            merged.append((s, e))
    return merged


def _intersect_intervals(a: list[tuple[float, float]], b: list[tuple[float, float]]) -> list[tuple[float, float]]:
    i = j = 0
    out: list[tuple[float, float]] = []
    while i < len(a) and j < len(b):
        s = max(a[i][0], b[j][0])
        e = min(a[i][1], b[j][1])
        if e - s > 1e-12:
            out.append((s, e))
        if a[i][1] < b[j][1]:
            i += 1
        else:
            j += 1
    return out


def is_spawn_safe_predictive(
    road: Road,
    candidate: tuple[int, float, float, float, float, float],
    existing: Sequence[tuple[int, float, float, float, float, float]],
    min_gap: float,
    band_height: float,
    horizon_steps: int = SPAWN_HORIZON_STEPS,
) -> bool:
    """Predictive spawn safety check, independent of player speed.

    State tuples are (lane, x, y, width, height, world_speed).
    Obstacles use speed 0. Uses reference frame player_speed=0:
    y(t) = y0 - world_speed * DT * t. Relative positions are player-speed independent.

    Analytic: linear motion gives linear gap/coverage constraints; we check
    interval intersections over [0, horizon_steps].
    """
    t_max = float(horizon_steps)
    cand_lane, _cx, cy0, _cw, ch, cv = candidate
    cand_r = (ch + band_height) / 2.0 + 1.0

    # (1) same-lane gap for candidate
    for lane, _x, y0, _w, h, v in existing:
        if int(lane) != int(cand_lane):
            continue
        threshold = (ch + h) / 2.0 + min_gap + 1.0
        d0 = cy0 - y0
        slope = -(cv - v) * DT
        bad = _linear_interval(d0, slope, -threshold, threshold, t_max)
        if bad is not None:
            trange = (int(math.floor(bad[0])) - 2, int(math.ceil(bad[1])) + 2)
            r = is_spawn_safe_predictive_stepwise(
                road, candidate, existing, min_gap, band_height, horizon_steps, t_range=trange
            )
            if not r:
                return False
            return is_spawn_safe_predictive_stepwise(
                road, candidate, existing, min_gap, band_height, horizon_steps
            )

    # (2) all lanes blocked in any band at any time
    # Build per-lane coverage intervals as functions of time: |y(t)-C| < r => C in (y-r,y+r)
    # We need exists t,C: for all lanes exists object covering C.
    # Check event times where boundaries coincide across lanes.
    objs: list[tuple[int, float, float, float]] = []
    for lane, _x, y0, _w, h, v in existing:
        objs.append((int(lane), float(y0), float(v), (h + band_height) / 2.0 + 1.0))
    objs.append((int(cand_lane), float(cy0), float(cv), cand_r))

    # Group by lane
    lane_objs: list[list[tuple[float, float, float]]] = [[] for _ in range(road.num_lanes)]
    for lane, y0, v, r in objs:
        if 0 <= lane < road.num_lanes:
            lane_objs[lane].append((y0, v, r))
    if any(len(lo) == 0 for lo in lane_objs):
        return True

    events: set[float] = {0.0, t_max}
    # boundary crossing times between any two objects in different lanes
    for la in range(road.num_lanes):
        for lb in range(la + 1, road.num_lanes):
            for y0a, va, ra in lane_objs[la]:
                for y0b, vb, rb in lane_objs[lb]:
                    # a_low = y0a-ra - va*DT*t, a_high = y0a+ra - va*DT*t
                    # Find t where a_low==b_high, a_high==b_low, a_low==b_low, a_high==b_high
                    # general: (y0a+sa*ra) - va*DT*t = (y0b+sb*rb) - vb*DT*t
                    # t = ((y0a+sa*ra) - (y0b+sb*rb)) / ((va-vb)*DT)
                    denom = (va - vb) * DT
                    for sa in (-1.0, 1.0):
                        for sb in (-1.0, 1.0):
                            if abs(denom) < 1e-12:
                                continue
                            t = ((y0a + sa * ra) - (y0b + sb * rb)) / denom
                            if -1e-9 <= t <= t_max + 1e-9:
                                events.add(min(t_max, max(0.0, t)))
    ev = sorted(events)
    # check midpoints
    for i in range(len(ev) - 1):
        t0, t1 = ev[i], ev[i + 1]
        if t1 - t0 <= 1e-12:
            continue
        t = (t0 + t1) / 2.0
        lane_intervals: list[list[tuple[float, float]]] = []
        for lo in lane_objs:
            ivs: list[tuple[float, float]] = []
            for y0, v, r in lo:
                yc = y0 - v * DT * t
                ivs.append((yc - r, yc + r))
            lane_intervals.append(_merge_intervals(ivs))
        inter = lane_intervals[0]
        for li in lane_intervals[1:]:
            inter = _intersect_intervals(inter, li)
            if not inter:
                break
        if inter:
            trange = (int(math.floor(t0)) - 2, int(math.ceil(t1)) + 2)
            r = is_spawn_safe_predictive_stepwise(
                road, candidate, existing, min_gap, band_height, horizon_steps, t_range=trange
            )
            if not r:
                return False
            return is_spawn_safe_predictive_stepwise(
                road, candidate, existing, min_gap, band_height, horizon_steps
            )
    # also check exact event times with small epsilon
    for t in ev:
        for eps in (0.0, 1e-9):
            tt = min(t_max, max(0.0, t + eps))
            lane_intervals = []
            for lo in lane_objs:
                ivs = []
                for y0, v, r in lo:
                    yc = y0 - v * DT * tt
                    ivs.append((yc - r, yc + r))
                lane_intervals.append(_merge_intervals(ivs))
            inter = lane_intervals[0]
            for li in lane_intervals[1:]:
                inter = _intersect_intervals(inter, li)
                if not inter:
                    break
            if inter:
                trange = (int(math.floor(t)) - 2, int(math.ceil(t)) + 2)
                r = is_spawn_safe_predictive_stepwise(
                    road, candidate, existing, min_gap, band_height, horizon_steps, t_range=trange
                )
                if not r:
                    return False
                return is_spawn_safe_predictive_stepwise(
                    road, candidate, existing, min_gap, band_height, horizon_steps
                )
    return True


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
        if np.any(gap < int(min_gap)):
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
    intersects = (bottoms > bt) & (tops < bb)  # (T,B,n)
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
    ) -> None:
        """Move traffic, apply following, remove off-screen cars, and spawn."""
        if not self.enabled:
            return

        for car in self.cars:
            car.update(dt, player_speed)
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

            x = self.road.lane_center_x(lane)
            y = -height / 2.0 - TRAFFIC_SPAWN_MARGIN
            existing_state: list[tuple[int, float, float, float, float, float]] = []
            for car in self.cars:
                existing_state.append((car.lane, car.x, car.y, float(car.width), float(car.height), car.speed))
            for r in external:
                existing_state.append((self.road.get_lane_from_x(r.centerx), float(r.centerx), float(r.centery), float(r.width), float(r.height), 0.0))
            candidate = (lane, float(x), y, float(width), float(height), float(speed))
            if not is_spawn_safe_predictive(
                self.road,
                candidate,
                existing_state,
                self.level["min_spawn_gap"],
                self.level["safe_band_height"],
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
