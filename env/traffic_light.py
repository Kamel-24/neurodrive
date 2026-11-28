"""Traffic light state machine and scrolling stop line.

The light cycles in simulation steps, not wall-clock seconds. Only one light is
active at a time. The stop line is a static world object, so it moves down by
``player_speed * dt``.
"""

from __future__ import annotations

import numpy as np
import pygame

from .config import (
    LevelConfig,
    LIGHT_CIRCLE_RADIUS,
    LIGHT_DESPAWN_MARGIN,
    LIGHT_GREEN_COLOR,
    LIGHT_HOUSING_COLOR,
    LIGHT_HOUSING_HEIGHT,
    LIGHT_HOUSING_WIDTH,
    LIGHT_NONE,
    LIGHT_OFF_COLOR,
    LIGHT_RED_COLOR,
    LIGHT_SPAWN_OFFSET,
    LIGHT_STATES,
    LIGHT_STOP_DISTANCE_MAX,
    LIGHT_SYMBOL_OFFSET_X,
    LIGHT_VALUES,
    LIGHT_YELLOW_COLOR,
    SCREEN_HEIGHT,
    STOPPED_SPEED_THRESHOLD,
    STOP_LINE_BORDER_COLOR,
    STOP_LINE_BORDER_WIDTH,
    STOP_LINE_COLOR,
    STOP_LINE_THICKNESS,
)
from .road import Road


class TrafficLight:
    """One active traffic light plus its stop line."""

    def __init__(
        self,
        road: Road,
        level: LevelConfig,
        rng: np.random.Generator | None = None,
    ) -> None:
        self.road = road
        self.level = level
        self.settings = level["traffic_light"]
        self.enabled = bool(self.settings["enabled"])
        self.rng = rng if rng is not None else np.random.default_rng()

        self.state: str = LIGHT_NONE
        self.stop_line_y: float = 0.0
        self.passed_line: bool = False
        self.red_violation: bool = False
        self.stopped_properly: bool = False
        self.has_stopped_for_red: bool = False
        self.active: bool = False

        self._state_elapsed_steps = 0
        self._stopped_this_red = False
        self._distance_since_last = 0.0
        self._next_spawn_distance = 0.0
        self.reset(self.rng)

    # ------------------------------------------------------------------
    # Lifecycle
    # ------------------------------------------------------------------
    def reset(self, rng: np.random.Generator) -> None:
        """Reset to a fresh light (or no light when disabled)."""
        self.rng = rng
        self.state = LIGHT_NONE
        self.stop_line_y = 0.0
        self.passed_line = False
        self.red_violation = False
        self.stopped_properly = False
        self.has_stopped_for_red = False
        self.active = False
        self._state_elapsed_steps = 0
        self._stopped_this_red = False
        self._distance_since_last = 0.0
        self._next_spawn_distance = float(
            self.rng.uniform(*self.settings["spawn_distance_range"])
        )
        if self.enabled:
            self._spawn_light()

    def update(
        self,
        dt: float,
        player_speed: float,
        player_front_y: float,
    ) -> None:
        """Advance state, stop line, violation, and stopped-properly logic."""
        self.red_violation = False
        self.stopped_properly = False
        if not self.enabled:
            return

        if not self.active:
            self._distance_since_last += max(0.0, player_speed) * dt
            if self._distance_since_last >= self._next_spawn_distance:
                self._spawn_light()
            return

        self._advance_state()
        previous_line_y = self.stop_line_y
        self.stop_line_y += max(0.0, player_speed) * dt

        if (
            not self.passed_line
            and previous_line_y < player_front_y <= self.stop_line_y
        ):
            self.passed_line = True
            if self.state == "red":
                self.red_violation = True

        if (
            self.state == "red"
            and not self.passed_line
            and not self._stopped_this_red
            and self.stop_line_y < player_front_y
            and player_speed <= STOPPED_SPEED_THRESHOLD
        ):
            self.stopped_properly = True
            self._stopped_this_red = True
            self.has_stopped_for_red = True

        if self.stop_line_y > SCREEN_HEIGHT + LIGHT_DESPAWN_MARGIN:
            self._deactivate_light()

    def _spawn_light(self) -> None:
        self.active = True
        self.state = "green"
        self.stop_line_y = -LIGHT_SPAWN_OFFSET
        self.passed_line = False
        self.red_violation = False
        self.stopped_properly = False
        self.has_stopped_for_red = False
        self._state_elapsed_steps = 0
        self._stopped_this_red = False
        self._distance_since_last = 0.0

    def _deactivate_light(self) -> None:
        self.active = False
        self.state = LIGHT_NONE
        self.passed_line = False
        self.red_violation = False
        self.stopped_properly = False
        self.has_stopped_for_red = False
        self._stopped_this_red = False
        self._distance_since_last = 0.0
        self._next_spawn_distance = float(
            self.rng.uniform(*self.settings["spawn_distance_range"])
        )

    def _advance_state(self) -> None:
        self._state_elapsed_steps += 1
        while self._state_elapsed_steps >= self._duration_for(self.state):
            self._state_elapsed_steps -= self._duration_for(self.state)
            index = LIGHT_STATES.index(self.state)
            self.state = LIGHT_STATES[(index + 1) % len(LIGHT_STATES)]
            if self.state == "red":
                self._stopped_this_red = False
                self.has_stopped_for_red = False

    def _duration_for(self, state: str) -> int:
        return int(self.settings[f"{state}_steps"])

    # ------------------------------------------------------------------
    # Public queries
    # ------------------------------------------------------------------
    @property
    def has_active_light(self) -> bool:
        """True while a light is on screen (including just after passing)."""
        return self.active

    @property
    def light(self) -> str:
        """Current light string: 'green', 'yellow', 'red', or 'none'."""
        return self.state if self.active else LIGHT_NONE

    @property
    def light_value(self) -> float:
        """Observation value: green=0.0, yellow=0.5, red=1.0, none=0.0."""
        return LIGHT_VALUES.get(self.state, 0.0) if self.active else 0.0

    @property
    def state_elapsed_steps(self) -> int:
        """Steps spent in the current state (for tests/debugging)."""
        return self._state_elapsed_steps

    def distance_to_stop_line(self, player_front_y: float) -> float:
        """Raw pixel distance to the stop line; negative after passing."""
        if not self.active:
            return 0.0
        return player_front_y - self.stop_line_y

    def normalized_stop_distance(self, player_front_y: float) -> float:
        """0 at the stop line, 1 far away / no light / already passed."""
        if not self.active or self.passed_line:
            return 1.0
        raw = player_front_y - self.stop_line_y
        if raw <= 0.0:
            return 1.0
        return min(raw / LIGHT_STOP_DISTANCE_MAX, 1.0)

    # ------------------------------------------------------------------
    # Rendering
    # ------------------------------------------------------------------
    def draw(self, surface: pygame.Surface) -> None:
        """Draw the stop line and the traffic-light symbol."""
        if not self.active:
            return

        line_y = round(self.stop_line_y)
        if -STOP_LINE_THICKNESS <= line_y <= SCREEN_HEIGHT + STOP_LINE_THICKNESS:
            line_width = round(self.road.road_right_x() - self.road.road_left_x())
            x = round(self.road.road_left_x())
            pygame.draw.rect(
                surface,
                STOP_LINE_BORDER_COLOR,
                (
                    x,
                    line_y - STOP_LINE_THICKNESS // 2 - STOP_LINE_BORDER_WIDTH,
                    line_width,
                    STOP_LINE_THICKNESS + 2 * STOP_LINE_BORDER_WIDTH,
                ),
            )
            pygame.draw.rect(
                surface,
                STOP_LINE_COLOR,
                (
                    x,
                    line_y - STOP_LINE_THICKNESS // 2,
                    line_width,
                    STOP_LINE_THICKNESS,
                ),
            )

        if -LIGHT_HOUSING_HEIGHT <= line_y <= SCREEN_HEIGHT + LIGHT_HOUSING_HEIGHT:
            center_x = round(self.road.road_right_x() + LIGHT_SYMBOL_OFFSET_X)
            housing = pygame.Rect(0, 0, LIGHT_HOUSING_WIDTH, LIGHT_HOUSING_HEIGHT)
            housing.center = (center_x, line_y)
            pygame.draw.rect(
                surface, LIGHT_HOUSING_COLOR, housing, border_radius=4
            )
            spacing = LIGHT_HOUSING_HEIGHT / (len(LIGHT_STATES) + 1)
            colors = {
                "green": LIGHT_GREEN_COLOR,
                "yellow": LIGHT_YELLOW_COLOR,
                "red": LIGHT_RED_COLOR,
            }
            for index, state_name in enumerate(LIGHT_STATES):
                center_y = round(housing.top + spacing * (index + 1))
                color = (
                    colors[state_name]
                    if state_name == self.state
                    else LIGHT_OFF_COLOR
                )
                pygame.draw.circle(
                    surface,
                    color,
                    (housing.centerx, center_y),
                    LIGHT_CIRCLE_RADIUS,
                )
