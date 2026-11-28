"""Fixed-timestep simulation core for NeuroDrive.

``Simulation`` owns the Road, player Car, traffic, obstacles, and traffic
light. It advances exactly one fixed timestep per ``step`` call and can run
with or without a window. Part 3 can wrap this class directly.
"""

from __future__ import annotations

import numbers
import os
from collections.abc import Sequence

import numpy as np
import pygame

from .car import Car, check_collision, decode_action
from .config import (
    DEFAULT_LEVEL,
    DT,
    OBSTACLE_BORDER_COLOR,
    OBSTACLE_BORDER_WIDTH,
    OBSTACLE_COLOR,
    OBSTACLE_DESPAWN_MARGIN,
    SAFE_PATH_MAX_REMOVALS,
    SCREEN_HEIGHT,
    SCREEN_WIDTH,
    TRAFFIC_DESPAWN_MARGIN,
    LevelConfig,
    get_level_config,
)
from .obstacles import ObstacleManager
from .road import Road
from .traffic import TrafficManager, find_blocked_band
from .traffic_light import TrafficLight

Info = dict[str, float | int | bool | str]
ActionInput = int | tuple[int, int] | list[int]


class Simulation:
    """Owns the world state and advances it in fixed steps.

    Args:
        render_mode: ``None`` for headless simulation, ``"human"`` to create a
            pygame window and allow ``render()``.
        seed: Optional seed for the internal numpy Generator.
        obstacles: Extra legacy obstacle rectangles from Part 1.
        level: ``"easy"``, ``"medium"``, or ``"hard"``.

    In headless mode no display is initialized. The SDL video/audio drivers are
    set to ``dummy`` as a safety net, but rendering methods are never called.
    """

    def __init__(
        self,
        render_mode: str | None = None,
        seed: int | None = None,
        obstacles: Sequence[pygame.Rect] | None = None,
        level: str = DEFAULT_LEVEL,
    ) -> None:
        if render_mode not in (None, "human"):
            raise ValueError("render_mode must be None or 'human'")

        self.render_mode = render_mode
        self.screen: pygame.Surface | None = None

        if render_mode == "human":
            pygame.display.init()
            pygame.font.init()
            self.screen = pygame.display.set_mode((SCREEN_WIDTH, SCREEN_HEIGHT))
            pygame.display.set_caption("NeuroDrive - Part 2")
        else:
            # Never open a window during training / benchmarking.
            os.environ.setdefault("SDL_VIDEODRIVER", "dummy")
            os.environ.setdefault("SDL_AUDIODRIVER", "dummy")

        self.road = Road()
        self.car = Car(self.road)
        self.obstacles: list[pygame.Rect] = list(obstacles) if obstacles else []

        self.level_name = level.lower()
        self.level: LevelConfig = get_level_config(self.level_name)
        self.traffic = TrafficManager(self.road, self.level)
        self.obstacle_manager = ObstacleManager(self.road, self.level)
        self.traffic_light = TrafficLight(self.road, self.level)

        self._seed = seed
        self.rng: np.random.Generator = np.random.default_rng(seed)
        self.distance: float = 0.0
        self.collision: bool = False
        self.off_road: bool = False
        self.red_violation: bool = False
        self.stopped_properly: bool = False
        self.done: bool = False
        self.safe_path_removals: int = 0
        self.visible_safe_path_removals: int = 0

        self.reset(seed=seed)

    # ------------------------------------------------------------------
    # Legacy Part 1 obstacle helpers
    # ------------------------------------------------------------------
    def set_obstacles(self, obstacles: Sequence[pygame.Rect]) -> None:
        """Replace the extra legacy obstacle list."""
        self.obstacles = list(obstacles)

    def add_obstacle(self, obstacle: pygame.Rect) -> None:
        """Append one extra legacy obstacle rectangle."""
        self.obstacles.append(obstacle)

    def clear_obstacles(self) -> None:
        """Remove all extra legacy obstacle rectangles."""
        self.obstacles.clear()

    # ------------------------------------------------------------------
    # Simulation API
    # ------------------------------------------------------------------
    def set_level(self, level_name: str) -> None:
        """Switch level, rebuild managers, and reset the episode."""
        self.level_name = level_name.lower()
        self.level = get_level_config(self.level_name)
        self.traffic = TrafficManager(self.road, self.level)
        self.obstacle_manager = ObstacleManager(self.road, self.level)
        self.traffic_light = TrafficLight(self.road, self.level)
        self.reset(seed=self._seed)

    def reset(self, seed: int | None = None) -> Info:
        """Reset the episode and return the initial info dictionary.

        Passing ``seed`` re-seeds the master Generator. Child Generators for
        traffic, obstacles, and the light are derived from it.
        """
        if seed is not None:
            self._seed = seed
            self.rng = np.random.default_rng(seed)

        child_seeds = self.rng.integers(0, 2**63 - 1, size=3)
        self.traffic.reset(np.random.default_rng(int(child_seeds[0])))
        self.obstacle_manager.reset(np.random.default_rng(int(child_seeds[1])))
        self.traffic_light.reset(np.random.default_rng(int(child_seeds[2])))

        self.road.reset()
        self.car.reset()
        self.distance = 0.0
        self.collision = False
        self.off_road = False
        self.red_violation = False
        self.stopped_properly = False
        self.done = False
        self.safe_path_removals = 0
        self.visible_safe_path_removals = 0
        return self._info()

    def step(self, action_or_inputs: ActionInput) -> Info:
        """Advance exactly one fixed timestep.

        Args:
            action_or_inputs: Discrete action integer 0..8, or a
                ``(steer, speed_cmd)`` pair.

        Returns:
            Info dict including collision, off_road, red_violation, light,
            distance, speed, and the Part 1 keys.
        """
        if self.done:
            return self._info()

        steer, speed_cmd = self._parse_action(action_or_inputs)
        self.car.apply_action(steer, speed_cmd)
        self.car.update(DT)
        self.road.update(self.car.speed, DT)
        self.distance += self.car.speed * DT
        player_front_y = self.car.y - self.car.height / 2.0

        self.traffic.update(
            DT,
            self.car.speed,
            self.obstacles,
            other_obstacles=self.obstacle_manager.obstacles,
        )
        self.obstacle_manager.update(
            DT,
            self.car.speed,
            self.obstacles,
            traffic_cars=self.traffic.cars,
        )
        self.traffic_light.update(DT, self.car.speed, player_front_y)

        player_rect = self.car.get_rect()
        self.collision = check_collision(
            player_rect, self.get_all_obstacle_rects()
        )
        self.off_road = self.road.is_off_road(player_rect)
        self._enforce_safe_path()
        self.visible_safe_path_removals = (
            self.traffic.visible_removals + self.obstacle_manager.visible_removals
        )
        self.red_violation = self.traffic_light.red_violation
        self.stopped_properly = self.traffic_light.stopped_properly
        self.done = self.collision or self.off_road
        return self._info()

    def get_all_obstacle_rects(self) -> list[pygame.Rect]:
        """Return traffic + obstacle + legacy collision rectangles."""
        return (
            self.traffic.get_rects()
            + self.obstacle_manager.get_rects()
            + list(self.obstacles)
        )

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

    def _enforce_safe_path(self) -> None:
        """Last-resort guard: never remove objects visible on screen.

        Spawn-time checks and traffic speed adaptation should prevent visible
        full-lane blocks. If a block still forms above the screen, remove only
        objects whose rect is completely above the visible screen.
        """
        for _ in range(SAFE_PATH_MAX_REMOVALS):
            rects = []
            lanes = []
            for car in self.traffic.cars:
                rects.append(car.get_rect())
                lanes.append(car.lane)
            for ob in self.obstacle_manager.obstacles:
                rects.append(ob.get_rect())
                lanes.append(ob.lane)
            band = find_blocked_band(
                self.road, rects, self.level["safe_band_height"], lanes=lanes
            )
            if band is None:
                return
            band_top, band_bottom, _ = band

            traffic_candidates = [
                car
                for car in self.traffic.cars
                if car.get_rect().bottom > band_top
                and car.get_rect().top < band_bottom
                and car.get_rect().bottom <= 0
            ]
            if traffic_candidates:
                self.traffic.remove_car(max(traffic_candidates, key=lambda c: c.y))
                self.safe_path_removals += 1
                continue

            obstacle_candidates = [
                obstacle
                for obstacle in self.obstacle_manager.obstacles
                if obstacle.get_rect().bottom > band_top
                and obstacle.get_rect().top < band_bottom
                and obstacle.get_rect().bottom <= 0
            ]
            if obstacle_candidates:
                self.obstacle_manager.remove_obstacle(
                    max(obstacle_candidates, key=lambda o: o.y)
                )
                self.safe_path_removals += 1
                continue
            return

    def _info(self) -> Info:
        return {
            "collision": self.collision,
            "off_road": self.off_road,
            "distance": self.distance,
            "speed": self.car.speed,
            "lane": self.car.current_lane,
            "target_lane": self.car.target_lane,
            "done": self.done,
            "red_violation": self.red_violation,
            "light": self.traffic_light.light,
            "stopped_properly": self.stopped_properly,
        }

    # ------------------------------------------------------------------
    # Rendering
    # ------------------------------------------------------------------
    def draw(self, surface: pygame.Surface) -> None:
        """Draw road, stop line/light, obstacles, traffic, then player."""
        self.road.draw(surface)
        self.traffic_light.draw(surface)
        self.obstacle_manager.draw(surface)

        for obstacle in self.obstacles:
            pygame.draw.rect(surface, OBSTACLE_COLOR, obstacle)
            pygame.draw.rect(
                surface,
                OBSTACLE_BORDER_COLOR,
                obstacle,
                width=OBSTACLE_BORDER_WIDTH,
            )

        self.traffic.draw(surface)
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
