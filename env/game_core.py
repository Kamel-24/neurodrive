"""Fixed-timestep simulation core for NeuroDrive.

``Simulation`` owns a Road and a Car, advances exactly one fixed timestep per
``step`` call, and can run with or without a window. Part 3's Gymnasium
``DrivingEnv`` can wrap this class directly; Part 2 can add traffic/obstacle
managers and feed their rects into ``set_obstacles`` / ``step``.
"""

from __future__ import annotations

import numbers
import os
from collections.abc import Sequence

import numpy as np
import pygame

from .car import Car, check_collision, decode_action
from .config import (
    DT,
    OBSTACLE_BORDER_COLOR,
    OBSTACLE_BORDER_WIDTH,
    OBSTACLE_COLOR,
    SCREEN_HEIGHT,
    SCREEN_WIDTH,
)
from .road import Road

Info = dict[str, float | int | bool]
ActionInput = int | tuple[int, int] | list[int]


class Simulation:
    """Owns the world state and advances it in fixed steps.

    Args:
        render_mode: ``None`` for headless simulation, ``"human"`` to create a
            pygame window and allow ``render()``.
        seed: Optional seed for the internal numpy Generator.
        obstacles: Initial screen-space obstacle rectangles.

    In headless mode no display is initialized. The SDL video/audio drivers are
    set to ``dummy`` as a safety net, but rendering methods are never called.
    """

    def __init__(
        self,
        render_mode: str | None = None,
        seed: int | None = None,
        obstacles: Sequence[pygame.Rect] | None = None,
    ) -> None:
        if render_mode not in (None, "human"):
            raise ValueError("render_mode must be None or 'human'")

        self.render_mode = render_mode
        self.screen: pygame.Surface | None = None

        if render_mode == "human":
            pygame.display.init()
            pygame.font.init()
            self.screen = pygame.display.set_mode((SCREEN_WIDTH, SCREEN_HEIGHT))
            pygame.display.set_caption("NeuroDrive - Part 1")
        else:
            # Never open a window during training / benchmarking.
            os.environ.setdefault("SDL_VIDEODRIVER", "dummy")
            os.environ.setdefault("SDL_AUDIODRIVER", "dummy")

        self.road = Road()
        self.car = Car(self.road)
        self.obstacles: list[pygame.Rect] = list(obstacles) if obstacles else []

        self._seed = seed
        self.rng: np.random.Generator = np.random.default_rng(seed)
        self.distance: float = 0.0
        self.collision: bool = False
        self.off_road: bool = False
        self.done: bool = False

        self.reset(seed=seed)

    # ------------------------------------------------------------------
    # Obstacles (Part 2 will replace this with a traffic/obstacle manager)
    # ------------------------------------------------------------------
    def set_obstacles(self, obstacles: Sequence[pygame.Rect]) -> None:
        """Replace the obstacle list. Rectangles are stored by reference."""
        self.obstacles = list(obstacles)

    def add_obstacle(self, obstacle: pygame.Rect) -> None:
        """Append one obstacle rectangle."""
        self.obstacles.append(obstacle)

    def clear_obstacles(self) -> None:
        """Remove all obstacle rectangles."""
        self.obstacles.clear()

    # ------------------------------------------------------------------
    # Simulation API
    # ------------------------------------------------------------------
    def reset(self, seed: int | None = None) -> Info:
        """Reset the episode and return the initial info dictionary.

        Passing ``seed`` re-seeds the internal numpy Generator. Omitting it
        continues the existing random stream, which is the usual Gymnasium
        behaviour and avoids repeating identical episodes.
        """
        if seed is not None:
            self._seed = seed
            self.rng = np.random.default_rng(seed)

        self.road.reset()
        self.car.reset()
        self.distance = 0.0
        self.collision = False
        self.off_road = False
        self.done = False
        return self._info()

    def step(self, action_or_inputs: ActionInput) -> Info:
        """Advance exactly one fixed timestep.

        Args:
            action_or_inputs: Discrete action integer 0..8, or a
                ``(steer, speed_cmd)`` pair.

        Returns:
            Info dict with at least ``collision``, ``off_road``, ``distance``,
            and ``speed``. Also includes ``done``, ``lane`` and ``target_lane``.
        """
        if self.done:
            return self._info()

        steer, speed_cmd = self._parse_action(action_or_inputs)
        self.car.apply_action(steer, speed_cmd)
        self.car.update(DT)
        self.road.update(self.car.speed, DT)
        self.distance += self.car.speed * DT

        player_rect = self.car.get_rect()
        self.collision = check_collision(player_rect, self.obstacles)
        self.off_road = self.road.is_off_road(player_rect)
        self.done = self.collision or self.off_road
        return self._info()

    def _parse_action(self, action_or_inputs: ActionInput) -> tuple[int, int]:
        if isinstance(action_or_inputs, numbers.Integral):
            return decode_action(int(action_or_inputs))

        if isinstance(action_or_inputs, (tuple, list)) and len(action_or_inputs) == 2:
            steer, speed_cmd = action_or_inputs
            if not isinstance(steer, numbers.Integral) or not isinstance(
                speed_cmd, numbers.Integral
            ):
                raise TypeError("steer and speed_cmd must be integers")
            return int(steer), int(speed_cmd)

        raise TypeError(
            "action must be an int 0..8 or a (steer, speed_cmd) pair"
        )

    def _info(self) -> Info:
        return {
            "collision": self.collision,
            "off_road": self.off_road,
            "distance": self.distance,
            "speed": self.car.speed,
            "lane": self.car.current_lane,
            "target_lane": self.car.target_lane,
            "done": self.done,
        }

    # ------------------------------------------------------------------
    # Rendering
    # ------------------------------------------------------------------
    def draw(self, surface: pygame.Surface) -> None:
        """Draw the current world state to ``surface``."""
        self.road.draw(surface)
        for obstacle in self.obstacles:
            pygame.draw.rect(surface, OBSTACLE_COLOR, obstacle)
            pygame.draw.rect(
                surface,
                OBSTACLE_BORDER_COLOR,
                obstacle,
                width=OBSTACLE_BORDER_WIDTH,
            )
        self.car.draw(surface)

    def render(self) -> None:
        """Draw and present one frame, but only in human mode."""
        if self.render_mode != "human" or self.screen is None:
            return
        self.draw(self.screen)
        pygame.display.flip()

    def close(self) -> None:
        """Release the display if this Simulation created one."""
        if self.render_mode == "human":
            pygame.display.quit()
            pygame.font.quit()
