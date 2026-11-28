"""Player car: lane changes, longitudinal speed, collision helpers, rendering.

The player car never moves vertically. Its ``y`` is fixed at ``PLAYER_Y`` and
forward motion is expressed by the Road scroll offset and by future world
objects (traffic / obstacles) moving down the screen. Any Part 2/3 object
should therefore be positioned relative to the player's fixed screen position.
"""

from __future__ import annotations

import numbers
from collections.abc import Iterable

import pygame

from .config import (
    ACCELERATION,
    BRAKE_DECELERATION,
    CAR_BORDER_RADIUS,
    CAR_COLOR,
    CAR_HEIGHT,
    CAR_SHADOW_COLOR,
    CAR_SHADOW_OFFSET,
    CAR_WINDOW_BOTTOM_OFFSET,
    CAR_WINDOW_COLOR,
    CAR_WINDOW_HEIGHT,
    CAR_WINDOW_MARGIN_X,
    CAR_WINDOW_TOP,
    CAR_WIDTH,
    INITIAL_SPEED,
    LANE_CHANGE_SPEED,
    MAX_SPEED,
    MIN_SPEED,
    NUM_ACTIONS,
    NUM_SPEED_ACTIONS,
    PLAYER_Y,
    SPEED_ACCELERATE,
    SPEED_BRAKE,
    SPEED_HOLD,
    STEER_LEFT,
    STEER_RIGHT,
    STEER_STAY,
)
from .road import Road


def decode_action(action: int) -> tuple[int, int]:
    """Decode Discrete(9) action -> ``(steer, speed_cmd)``.

    ``steer = action // 3`` and ``speed_cmd = action % 3``, where
    steer is 0/1/2 = left/stay/right and speed is 0/1/2 = brake/hold/accelerate.
    """
    if not isinstance(action, numbers.Integral):
        raise TypeError("action must be an integer")
    value = int(action)
    if not 0 <= value < NUM_ACTIONS:
        raise ValueError(f"action must be in [0, {NUM_ACTIONS - 1}], got {value}")
    return divmod(value, NUM_SPEED_ACTIONS)


def check_collision(
    player_rect: pygame.Rect,
    list_of_rects: Iterable[pygame.Rect],
) -> bool:
    """Return True if the player rect intersects any obstacle rect."""
    for obstacle_rect in list_of_rects:
        if player_rect.colliderect(obstacle_rect):
            return True
    return False


class Car:
    """Lane-constrained player car with smooth lateral movement.

    New steering commands are **ignored** while a lane change is in progress.
    The car must finish moving to its target lane center before another lane
    change can start. Speed commands are accepted at any time.
    """

    # Convenience alias so both ``Car.decode_action(a)`` and the module-level
    # ``decode_action(a)`` are available to later parts.
    decode_action = staticmethod(decode_action)

    def __init__(
        self,
        road: Road,
        lane: int | None = None,
        initial_speed: float = INITIAL_SPEED,
    ) -> None:
        self.road = road
        self.width = CAR_WIDTH
        self.height = CAR_HEIGHT
        self._initial_speed = max(MIN_SPEED, min(initial_speed, MAX_SPEED))

        self.x: float = 0.0
        self.y: float = PLAYER_Y
        self.speed: float = self._initial_speed
        self.current_lane: int = 0
        self.target_lane: int = 0
        self._speed_command: int = SPEED_HOLD

        self.reset(lane)

    # ------------------------------------------------------------------
    # State / properties
    # ------------------------------------------------------------------
    @property
    def normalized_speed(self) -> float:
        """Speed normalized to [0, 1] against MAX_SPEED."""
        if MAX_SPEED <= MIN_SPEED:
            return 0.0
        return max(0.0, min(self.speed / MAX_SPEED, 1.0))

    @property
    def normalized_lane(self) -> float:
        """Continuous lane position: 0.0 leftmost center, 1.0 rightmost center."""
        if self.road.num_lanes <= 1:
            return 0.0
        left_center = self.road.lane_center_x(0)
        right_center = self.road.lane_center_x(self.road.num_lanes - 1)
        span = right_center - left_center
        if span <= 0:
            return 0.0
        return max(0.0, min((self.x - left_center) / span, 1.0))

    @property
    def is_changing_lane(self) -> bool:
        """True while the car is moving toward a different lane center."""
        return self.current_lane != self.target_lane

    # ------------------------------------------------------------------
    # Simulation
    # ------------------------------------------------------------------
    def reset(self, lane: int | None = None) -> None:
        """Reset to the center lane (or ``lane``), fixed y, and initial speed."""
        if lane is None:
            lane = self.road.num_lanes // 2
        if not 0 <= lane < self.road.num_lanes:
            raise IndexError(
                f"lane {lane} out of range for {self.road.num_lanes} lanes"
            )

        self.x = self.road.lane_center_x(lane)
        self.y = PLAYER_Y
        self.speed = self._initial_speed
        self.current_lane = lane
        self.target_lane = lane
        self._speed_command = SPEED_HOLD

    def apply_action(self, steer: int, speed_cmd: int) -> None:
        """Request a steering and speed action for the next ``update``.

        Args:
            steer: 0 = left, 1 = stay, 2 = right.
            speed_cmd: 0 = brake, 1 = hold, 2 = accelerate.

        A steering request is ignored if a lane change is already in progress.
        The speed command is consumed by the next call to ``update``.
        """
        if not isinstance(steer, numbers.Integral) or not isinstance(
            speed_cmd, numbers.Integral
        ):
            raise TypeError("steer and speed_cmd must be integers")
        steer = int(steer)
        speed_cmd = int(speed_cmd)

        if steer not in (STEER_LEFT, STEER_STAY, STEER_RIGHT):
            raise ValueError(f"steer must be 0, 1, or 2, got {steer}")
        if speed_cmd not in (SPEED_BRAKE, SPEED_HOLD, SPEED_ACCELERATE):
            raise ValueError(f"speed_cmd must be 0, 1, or 2, got {speed_cmd}")

        if steer != STEER_STAY and not self.is_changing_lane:
            requested_lane = self.current_lane + (steer - 1)
            self.target_lane = max(
                0, min(requested_lane, self.road.num_lanes - 1)
            )

        self._speed_command = speed_cmd

    def update(self, dt: float) -> None:
        """Advance speed and lateral position by exactly ``dt`` seconds.

        This method contains no drawing code and is safe to call headlessly.
        """
        if dt <= 0.0:
            return

        self._update_speed(dt)
        self._update_lane_change(dt)

    def _update_speed(self, dt: float) -> None:
        if self._speed_command == SPEED_BRAKE:
            self.speed -= BRAKE_DECELERATION * dt
        elif self._speed_command == SPEED_ACCELERATE:
            self.speed += ACCELERATION * dt

        self.speed = max(MIN_SPEED, min(self.speed, MAX_SPEED))
        self._speed_command = SPEED_HOLD  # Each command lasts one timestep.

    def _update_lane_change(self, dt: float) -> None:
        if not self.is_changing_lane:
            return

        target_x = self.road.lane_center_x(self.target_lane)
        max_step = LANE_CHANGE_SPEED * dt
        delta = target_x - self.x

        if abs(delta) <= max_step:
            self.x = target_x
            self.current_lane = self.target_lane
        else:
            self.x += max_step if delta > 0.0 else -max_step

    def get_rect(self) -> pygame.Rect:
        """Return the car's collision rectangle in screen coordinates."""
        return pygame.Rect(
            round(self.x - self.width / 2),
            round(self.y - self.height / 2),
            self.width,
            self.height,
        )

    # ------------------------------------------------------------------
    # Rendering
    # ------------------------------------------------------------------
    def draw(self, surface: pygame.Surface) -> None:
        """Draw the car. Never called during headless simulation."""
        rect = self.get_rect()

        shadow = rect.move(*CAR_SHADOW_OFFSET)
        pygame.draw.rect(
            surface, CAR_SHADOW_COLOR, shadow, border_radius=CAR_BORDER_RADIUS
        )
        pygame.draw.rect(
            surface, CAR_COLOR, rect, border_radius=CAR_BORDER_RADIUS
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
            surface, CAR_WINDOW_COLOR, windshield, border_radius=CAR_BORDER_RADIUS // 2
        )
        pygame.draw.rect(
            surface, CAR_WINDOW_COLOR, rear_window, border_radius=CAR_BORDER_RADIUS // 2
        )
