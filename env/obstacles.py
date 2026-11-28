"""Static world obstacles: cones, boxes, and stopped cars.

Obstacles are stationary in world space, so their screen y increases by
``player_speed * dt``. They share the safe-path spawn rule with traffic.
"""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np
import pygame

from .config import (
    BOX_BORDER_COLOR,
    BOX_COLOR,
    BOX_HEIGHT,
    BOX_WIDTH,
    CAR_BORDER_RADIUS,
    CAR_WINDOW_BOTTOM_OFFSET,
    CAR_WINDOW_COLOR,
    CAR_WINDOW_HEIGHT,
    CAR_WINDOW_MARGIN_X,
    CAR_WINDOW_TOP,
    CONE_COLOR,
    CONE_HEIGHT,
    CONE_STRIPE_COLOR,
    CONE_WIDTH,
    LevelConfig,
    OBSTACLE_BORDER_WIDTH,
    OBSTACLE_DESPAWN_MARGIN,
    OBSTACLE_SPAWN_MARGIN,
    SCREEN_HEIGHT,
    SPAWN_MAX_ATTEMPTS,
    SPAWN_RETRY_STEPS,
    STOPPED_CAR_COLOR,
    STOPPED_CAR_HEIGHT,
    STOPPED_CAR_WIDTH,
    STOPPED_CAR_WINDOW_COLOR,
)
from .road import Road
from .traffic import is_spawn_safe

OBSTACLE_SPECS: dict[str, tuple[int, int]] = {
    "cone": (CONE_WIDTH, CONE_HEIGHT),
    "box": (BOX_WIDTH, BOX_HEIGHT),
    "stopped_car": (STOPPED_CAR_WIDTH, STOPPED_CAR_HEIGHT),
}


class Obstacle:
    """A static obstacle in world space."""

    def __init__(
        self,
        obstacle_type: str,
        lane: int,
        x: float,
        y: float,
        width: int,
        height: int,
    ) -> None:
        self.obstacle_type = obstacle_type
        self.lane = lane
        self.x = x
        self.y = y
        self.width = width
        self.height = height

    def update(self, dt: float, player_speed: float) -> None:
        """Move down the screen as the player advances."""
        self.y += max(0.0, player_speed) * dt

    def get_rect(self) -> pygame.Rect:
        """Return the obstacle collision rectangle."""
        return pygame.Rect(
            round(self.x - self.width / 2),
            round(self.y - self.height / 2),
            self.width,
            self.height,
        )

    def draw(self, surface: pygame.Surface) -> None:
        """Render the obstacle using simple shapes."""
        rect = self.get_rect()
        if self.obstacle_type == "cone":
            top = (rect.centerx, rect.top)
            left = (rect.left, rect.bottom)
            right = (rect.right, rect.bottom)
            pygame.draw.polygon(surface, CONE_COLOR, (top, left, right))
            stripe = pygame.Rect(
                rect.left,
                rect.centery,
                rect.width,
                max(1, rect.height // 5),
            )
            pygame.draw.rect(surface, CONE_STRIPE_COLOR, stripe)
        elif self.obstacle_type == "box":
            pygame.draw.rect(surface, BOX_COLOR, rect)
            pygame.draw.rect(
                surface, BOX_BORDER_COLOR, rect, width=OBSTACLE_BORDER_WIDTH
            )
        else:
            pygame.draw.rect(
                surface,
                STOPPED_CAR_COLOR,
                rect,
                border_radius=CAR_BORDER_RADIUS,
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
                STOPPED_CAR_WINDOW_COLOR,
                windshield,
                border_radius=CAR_BORDER_RADIUS // 2,
            )
            pygame.draw.rect(
                surface,
                STOPPED_CAR_WINDOW_COLOR,
                rear_window,
                border_radius=CAR_BORDER_RADIUS // 2,
            )


class ObstacleManager:
    """Spawn and update static obstacles for one level."""

    def __init__(
        self,
        road: Road,
        level: LevelConfig,
        rng: np.random.Generator | None = None,
    ) -> None:
        self.road = road
        self.level = level
        self.settings = level["obstacles"]
        self.enabled = bool(self.settings["enabled"])
        self.obstacles: list[Obstacle] = []
        self.rng = rng if rng is not None else np.random.default_rng()
        self._spawn_timer = 0
        self._types = list(self.settings["type_weights"])
        cumulative = np.cumsum(
            [self.settings["type_weights"][name] for name in self._types],
            dtype=float,
        )
        self._cumulative = cumulative / cumulative[-1]

    def reset(self, rng: np.random.Generator) -> None:
        """Clear obstacles and attach a fresh seeded Generator."""
        self.rng = rng
        self.obstacles.clear()
        self._spawn_timer = 0

    def update(
        self,
        dt: float,
        player_speed: float,
        other_rects: Sequence[pygame.Rect] = (),
    ) -> None:
        """Move obstacles down, remove them, and spawn new ones."""
        if not self.enabled:
            return

        for obstacle in self.obstacles:
            obstacle.update(dt, player_speed)
        self._remove_offscreen()

        # Pause spawning while the player is stationary: obstacles would pile up
        # above the screen and appear as an artificial wall on resume.
        if player_speed <= 0.0:
            self._spawn_timer = 0
            return

        self._spawn_timer -= 1
        if self._spawn_timer <= 0:
            if self._try_spawn(other_rects):
                low, high = self.settings["spawn_interval_steps"]
                self._spawn_timer = int(self.rng.integers(low, high + 1))
            else:
                self._spawn_timer = SPAWN_RETRY_STEPS

    def get_rects(self) -> list[pygame.Rect]:
        """Return collision rectangles for all obstacles."""
        return [obstacle.get_rect() for obstacle in self.obstacles]

    def remove_obstacle(self, obstacle: Obstacle) -> None:
        """Remove an obstacle (used by the runtime safe-path guard)."""
        if obstacle in self.obstacles:
            self.obstacles.remove(obstacle)

    def draw(self, surface: pygame.Surface) -> None:
        """Render all obstacles."""
        for obstacle in self.obstacles:
            obstacle.draw(surface)

    def _remove_offscreen(self) -> None:
        self.obstacles = [
            obstacle
            for obstacle in self.obstacles
            if obstacle.get_rect().top <= SCREEN_HEIGHT + OBSTACLE_DESPAWN_MARGIN
        ]

    def _try_spawn(self, other_rects: Sequence[pygame.Rect]) -> bool:
        types = self._types
        cumulative = self._cumulative
        existing = self.get_rects() + list(other_rects)

        for _ in range(SPAWN_MAX_ATTEMPTS):
            pick = float(self.rng.random())
            obstacle_type = types[int(np.searchsorted(cumulative, pick, side="right"))]
            width, height = OBSTACLE_SPECS[obstacle_type]
            lane = int(self.rng.integers(0, self.road.num_lanes))
            y = -height / 2.0 - OBSTACLE_SPAWN_MARGIN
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

            self.obstacles.append(
                Obstacle(
                    obstacle_type=obstacle_type,
                    lane=lane,
                    x=self.road.lane_center_x(lane),
                    y=y,
                    width=width,
                    height=height,
                )
            )
            return True
        return False
