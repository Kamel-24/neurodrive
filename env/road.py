"""Road geometry, scrolling state, and rendering for NeuroDrive.

The Road is pure logic plus an optional ``draw`` method. ``update`` never
touches a Surface, so the same road can run in a headless training loop.
"""

from __future__ import annotations

import pygame

from .config import (
    DASH_LENGTH,
    DASH_PERIOD,
    LANE_MARKER_COLOR,
    LANE_MARKER_WIDTH,
    LANE_WIDTH,
    NUM_LANES,
    ROAD_COLOR,
    ROAD_EDGE_COLOR,
    ROAD_EDGE_WIDTH,
    SCREEN_HEIGHT,
    SCREEN_WIDTH,
    SHOULDER_COLOR,
)


class Road:
    """A centered, multi-lane highway.

    Coordinates are screen-space pixels. The player's car remains at a fixed
    ``y``; forward motion is represented by ``scroll_offset`` and by world
    objects moving down the screen (Part 2 will own those objects).
    """

    def __init__(
        self,
        num_lanes: int = NUM_LANES,
        lane_width: int = LANE_WIDTH,
        screen_width: int = SCREEN_WIDTH,
        screen_height: int = SCREEN_HEIGHT,
    ) -> None:
        if num_lanes < 1:
            raise ValueError("num_lanes must be at least 1")
        if lane_width <= 0:
            raise ValueError("lane_width must be positive")

        self.num_lanes = num_lanes
        self.lane_width = float(lane_width)
        self.screen_width = screen_width
        self.screen_height = screen_height

        road_width = self.num_lanes * self.lane_width
        self._road_left_x = (screen_width - road_width) / 2.0
        self._road_right_x = self._road_left_x + road_width

        # Scroll state in pixels. Kept modulo DASH_PERIOD to avoid unbounded
        # growth during long training runs.
        self.scroll_offset: float = 0.0

    # ------------------------------------------------------------------
    # Geometry
    # ------------------------------------------------------------------
    def lane_center_x(self, lane_index: int) -> float:
        """Return the x coordinate of the center of ``lane_index``."""
        if not 0 <= lane_index < self.num_lanes:
            raise IndexError(
                f"lane_index {lane_index} out of range for {self.num_lanes} lanes"
            )
        return self._road_left_x + (lane_index + 0.5) * self.lane_width

    def road_left_x(self) -> float:
        """Return the left edge of the drivable road surface."""
        return self._road_left_x

    def road_right_x(self) -> float:
        """Return the right edge of the drivable road surface."""
        return self._road_right_x

    def get_lane_from_x(self, x: float) -> int:
        """Return the lane index containing screen x, clamped to the road."""
        if x <= self._road_left_x:
            return 0
        if x >= self._road_right_x:
            return self.num_lanes - 1

        lane = int((x - self._road_left_x) / self.lane_width)
        return max(0, min(lane, self.num_lanes - 1))

    def is_off_road(self, rect: pygame.Rect) -> bool:
        """Return True when ``rect`` extends past either road edge."""
        return (
            rect.left < self._road_left_x
            or rect.right > self._road_right_x
        )

    # ------------------------------------------------------------------
    # Simulation
    # ------------------------------------------------------------------
    def reset(self) -> None:
        """Reset scrolling state (used by Simulation.reset)."""
        self.scroll_offset = 0.0

    def update(self, speed: float, dt: float) -> None:
        """Advance the scrolling dashes by the player's forward speed.

        Args:
            speed: Player speed in pixels/second.
            dt: Fixed timestep in seconds.
        """
        self.scroll_offset = (
            self.scroll_offset + max(0.0, speed) * dt
        ) % DASH_PERIOD

    # ------------------------------------------------------------------
    # Rendering
    # ------------------------------------------------------------------
    def draw(self, surface: pygame.Surface) -> None:
        """Draw the road. Never called during headless simulation."""
        surface.fill(SHOULDER_COLOR)

        road_rect = pygame.Rect(
            round(self._road_left_x),
            0,
            round(self._road_right_x - self._road_left_x),
            surface.get_height(),
        )
        pygame.draw.rect(surface, ROAD_COLOR, road_rect)

        self._draw_edge_lines(surface)
        self._draw_lane_dashes(surface)

    def _draw_edge_lines(self, surface: pygame.Surface) -> None:
        left = round(self._road_left_x)
        right = round(self._road_right_x - ROAD_EDGE_WIDTH)
        pygame.draw.rect(
            surface,
            ROAD_EDGE_COLOR,
            (left, 0, ROAD_EDGE_WIDTH, surface.get_height()),
        )
        pygame.draw.rect(
            surface,
            ROAD_EDGE_COLOR,
            (right, 0, ROAD_EDGE_WIDTH, surface.get_height()),
        )

    def _draw_lane_dashes(self, surface: pygame.Surface) -> None:
        height = surface.get_height()
        offset = self.scroll_offset % DASH_PERIOD

        for divider in range(1, self.num_lanes):
            x = round(self._road_left_x + divider * self.lane_width)
            y = offset - DASH_PERIOD
            while y < height:
                if y + DASH_LENGTH > 0:
                    pygame.draw.rect(
                        surface,
                        LANE_MARKER_COLOR,
                        (
                            x - LANE_MARKER_WIDTH // 2,
                            round(y),
                            LANE_MARKER_WIDTH,
                            DASH_LENGTH,
                        ),
                    )
                y += DASH_PERIOD
