"""Raycast sensors for NeuroDrive (Part 3).

Angle convention (documented for the whole team):
- 0 degrees  = straight ahead, i.e. up the screen (negative screen-y).
- negative   = left.
- positive   = right.
- -90        = pure left, +90 = pure right.

Direction for angle ``a`` degrees: ``dx = sin(a)``, ``dy = -cos(a)``.

Ray origin: the center of the player collision rectangle (``car.x, car.y`` in
screen coordinates). Each ray reports the nearest hit among: traffic/obstacle
rectangles (from ``Simulation.get_all_obstacle_rects()``) and the road edge
lines. Rects are clipped to the visible screen area (y >= 0) so rays never see
objects above the top of the screen, where the runtime safe-path guard may
remove cars. Distances are normalized by ``RAY_MAX_RANGE`` and clipped to
[0, 1], where 0 means touching at/near the origin and 1 means nothing within
range.
"""

from __future__ import annotations

import math
from collections.abc import Sequence

import numpy as np
import pygame

from .config import (
    NUM_RAYS,
    RAY_ANGLES_DEG,
    RAY_MAX_RANGE,
    SCREEN_HEIGHT,
    SCREEN_WIDTH,
)
from .road import Road

# Precompute direction vectors for the configured rays.
_RAY_ANGLES_RAD = np.deg2rad(np.asarray(RAY_ANGLES_DEG, dtype=np.float32))
RAY_DIRECTIONS: np.ndarray = np.stack(
    [np.sin(_RAY_ANGLES_RAD), -np.cos(_RAY_ANGLES_RAD)], axis=1
).astype(np.float32)


def _rects_to_array(rects: Sequence[pygame.Rect]) -> np.ndarray:
    """Convert pygame rects to a float32 array of [minx, miny, maxx, maxy].

    Rects are clipped to the visible screen (y >= 0, within screen bounds).
    Degenerate/fully invisible rects are dropped.
    """
    if not rects:
        return np.empty((0, 4), dtype=np.float32)

    arr = np.empty((len(rects), 4), dtype=np.float32)
    count = 0
    for rect in rects:
        minx = float(rect.left)
        miny = float(rect.top)
        maxx = float(rect.right)
        maxy = float(rect.bottom)
        # Clip to visible screen area. Decision 4: ignore parts above y=0.
        miny = max(miny, 0.0)
        minx = max(minx, 0.0)
        maxx = min(maxx, float(SCREEN_WIDTH))
        maxy = min(maxy, float(SCREEN_HEIGHT))
        if maxx <= minx or maxy <= miny:
            continue
        arr[count] = (minx, miny, maxx, maxy)
        count += 1
    return arr[:count]


class RaySensor:
    """Seven-ray distance sensor around the player car."""

    def __init__(
        self,
        num_rays: int = NUM_RAYS,
        angles_deg: Sequence[float] = RAY_ANGLES_DEG,
        max_range: float = RAY_MAX_RANGE,
    ) -> None:
        if num_rays != len(angles_deg):
            raise ValueError("num_rays must match len(angles_deg)")
        self.num_rays = num_rays
        self.angles_deg = tuple(float(a) for a in angles_deg)
        self.max_range = float(max_range)
        angles_rad = np.deg2rad(np.asarray(self.angles_deg, dtype=np.float32))
        self.directions = np.stack(
            [np.sin(angles_rad), -np.cos(angles_rad)], axis=1
        ).astype(np.float32)
        self._last_distances = np.ones(self.num_rays, dtype=np.float32)
        self._last_hits = np.zeros((self.num_rays, 2), dtype=np.float32)

    @property
    def last_distances(self) -> np.ndarray:
        """Normalized distances from the most recent scan, shape (num_rays,)."""
        return self._last_distances

    @property
    def last_hits(self) -> np.ndarray:
        """Hit points from the most recent scan, shape (num_rays, 2)."""
        return self._last_hits

    def scan(
        self,
        origin_x: float,
        origin_y: float,
        rects: Sequence[pygame.Rect],
        road: Road,
    ) -> np.ndarray:
        """Cast all rays and return normalized distances, shape (num_rays,).

        Args:
            origin_x, origin_y: Ray origin (player rect center).
            rects: Collision rectangles (traffic + obstacles).
            road: Road, used for left/right edge boundaries.
        """
        ox = float(origin_x)
        oy = float(origin_y)
        dirs = self.directions
        max_range = self.max_range
        distances = np.full(self.num_rays, max_range, dtype=np.float32)

        rect_arr = _rects_to_array(rects)
        if rect_arr.shape[0] > 0:
            distances = np.minimum(
                distances, self._ray_rect_distances(ox, oy, dirs, rect_arr, max_range)
            )

        distances = np.minimum(
            distances, self._ray_road_edge_distances(ox, oy, dirs, road, max_range)
        )

        distances = np.clip(distances, 0.0, max_range)
        normalized = (distances / max_range).astype(np.float32)
        self._last_distances = normalized
        self._last_hits = np.stack(
            [ox + dirs[:, 0] * distances, oy + dirs[:, 1] * distances], axis=1
        ).astype(np.float32)
        return normalized.copy()

    def get_ray_hits(self) -> np.ndarray:
        """Return hit/end points for the last scan, shape (num_rays, 2)."""
        return self._last_hits.copy()

    # ------------------------------------------------------------------
    # Internal ray intersection helpers
    # ------------------------------------------------------------------
    def _ray_rect_distances(
        self,
        ox: float,
        oy: float,
        dirs: np.ndarray,
        rects: np.ndarray,
        max_range: float,
    ) -> np.ndarray:
        """Slab-method ray/AABB intersection, vectorized over rays and rects.

        Returns per-ray nearest hit distance (max_range if no hit).
        """
        # dirs: (R,2), rects: (N,4) [minx,miny,maxx,maxy]
        dx = dirs[:, 0][:, None]  # (R,1)
        dy = dirs[:, 1][:, None]
        minx = rects[None, :, 0]
        miny = rects[None, :, 1]
        maxx = rects[None, :, 2]
        maxy = rects[None, :, 3]

        # X slabs
        with np.errstate(divide="ignore", invalid="ignore"):
            t1x = (minx - ox) / dx
            t2x = (maxx - ox) / dx
        tminx = np.minimum(t1x, t2x)
        tmaxx = np.maximum(t1x, t2x)
        # Parallel to x slabs: if origin outside slab, no hit; if inside, infinite.
        parallel_x = dx == 0.0
        inside_x = (ox >= minx) & (ox <= maxx)
        tminx = np.where(parallel_x, np.where(inside_x, -np.inf, np.inf), tminx)
        tmaxx = np.where(parallel_x, np.where(inside_x, np.inf, -np.inf), tmaxx)

        with np.errstate(divide="ignore", invalid="ignore"):
            t1y = (miny - oy) / dy
            t2y = (maxy - oy) / dy
        tminy = np.minimum(t1y, t2y)
        tmaxy = np.maximum(t1y, t2y)
        parallel_y = dy == 0.0
        inside_y = (oy >= miny) & (oy <= maxy)
        tminy = np.where(parallel_y, np.where(inside_y, -np.inf, np.inf), tminy)
        tmaxy = np.where(parallel_y, np.where(inside_y, np.inf, -np.inf), tmaxy)

        t_enter = np.maximum(tminx, tminy)
        t_exit = np.minimum(tmaxx, tmaxy)
        hit = (t_exit >= t_enter) & (t_exit >= 0.0)
        # If origin inside rect, distance is 0.
        t_hit = np.where(t_enter >= 0.0, t_enter, 0.0)
        t_hit = np.where(hit, t_hit, max_range)
        t_hit = np.where(t_hit <= max_range, t_hit, max_range)
        return t_hit.min(axis=1).astype(np.float32)

    def _ray_road_edge_distances(
        self,
        ox: float,
        oy: float,
        dirs: np.ndarray,
        road: Road,
        max_range: float,
    ) -> np.ndarray:
        """Intersect rays with the left and right road boundary lines."""
        distances = np.full(self.num_rays, max_range, dtype=np.float32)
        for edge_x in (road.road_left_x(), road.road_right_x()):
            dx = dirs[:, 0]
            dy = dirs[:, 1]
            parallel = np.abs(dx) < 1e-8
            with np.errstate(divide="ignore", invalid="ignore"):
                t = (edge_x - ox) / dx
            y_hit = oy + dy * t
            valid = (~parallel) & (t >= 0.0) & (t <= max_range)
            # Road edges are full-height boundaries; accept any on-screen-ish y.
            valid &= (y_hit >= -1.0) & (y_hit <= SCREEN_HEIGHT + 1.0)
            distances = np.where(valid, np.minimum(distances, t.astype(np.float32)), distances)
        return distances


def draw_rays(
    surface: pygame.Surface,
    origin_x: float,
    origin_y: float,
    hits: np.ndarray,
    distances: np.ndarray | None = None,
) -> None:
    """Draw debug rays. Rendering only; never used in headless mode."""
    origin = (round(origin_x), round(origin_y))
    for i, hit in enumerate(hits):
        end = (round(float(hit[0])), round(float(hit[1])))
        dist = 1.0 if distances is None else float(distances[i])
        # Green when clear, red when close.
        r = int(255 * (1.0 - dist))
        g = int(200 * dist)
        color = (r, g, 60)
        pygame.draw.line(surface, color, origin, end, 1)
        pygame.draw.circle(surface, color, end, 3)
