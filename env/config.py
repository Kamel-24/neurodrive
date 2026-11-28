"""Shared configuration for NeuroDrive.

Part 1 keeps this file deliberately small. Part 2 can extend it with level
definitions (Easy / Medium / Hard), traffic parameters, and obstacle settings.
All gameplay-relevant values live here so the simulation logic stays free of
magic numbers.
"""

from __future__ import annotations

# ---------------------------------------------------------------------------
# Window / timing
# ---------------------------------------------------------------------------
SCREEN_WIDTH: int = 960
SCREEN_HEIGHT: int = 720
FPS: int = 60
DT: float = 1.0 / FPS  # Fixed simulation timestep in seconds.
MAX_FRAME_TIME: float = 0.25  # Clamp long frames to avoid huge catch-up loops.
MAX_STEPS_PER_FRAME: int = 5

# ---------------------------------------------------------------------------
# Road geometry
# ---------------------------------------------------------------------------
NUM_LANES: int = 3
ROAD_MARGIN: int = 120  # Shoulder width on each side of the default 3-lane road.
ROAD_WIDTH: int = SCREEN_WIDTH - 2 * ROAD_MARGIN
LANE_WIDTH: int = ROAD_WIDTH // NUM_LANES

LANE_MARKER_WIDTH: int = 4
ROAD_EDGE_WIDTH: int = 6
DASH_LENGTH: int = 42
DASH_GAP: int = 34
DASH_PERIOD: int = DASH_LENGTH + DASH_GAP

# ---------------------------------------------------------------------------
# Player car
# ---------------------------------------------------------------------------
CAR_WIDTH: int = 60
CAR_HEIGHT: int = 104
PLAYER_Y: float = SCREEN_HEIGHT - 140.0  # Fixed screen-space y position.

MAX_SPEED: float = 360.0  # Pixels per second.
MIN_SPEED: float = 0.0
INITIAL_SPEED: float = 120.0
ACCELERATION: float = 180.0  # Pixels per second squared.
BRAKE_DECELERATION: float = 420.0  # Pixels per second squared.
LANE_CHANGE_SPEED: float = 360.0  # Horizontal pixels per second.

# Action encoding: Discrete(9), action = steer * 3 + speed.
NUM_STEER_ACTIONS: int = 3
NUM_SPEED_ACTIONS: int = 3
NUM_ACTIONS: int = NUM_STEER_ACTIONS * NUM_SPEED_ACTIONS

# Steering values.
STEER_LEFT: int = 0
STEER_STAY: int = 1
STEER_RIGHT: int = 2

# Speed values.
SPEED_BRAKE: int = 0
SPEED_HOLD: int = 1
SPEED_ACCELERATE: int = 2

# ---------------------------------------------------------------------------
# Temporary Part 1 obstacles (replace with Part 2 obstacles module)
# ---------------------------------------------------------------------------
OBSTACLE_WIDTH: int = 80
OBSTACLE_HEIGHT: int = 80
OBSTACLE_BORDER_WIDTH: int = 3

# ---------------------------------------------------------------------------
# Colors (RGB)
# ---------------------------------------------------------------------------
SHOULDER_COLOR: tuple[int, int, int] = (54, 78, 58)
ROAD_COLOR: tuple[int, int, int] = (58, 61, 66)
LANE_MARKER_COLOR: tuple[int, int, int] = (232, 232, 225)
ROAD_EDGE_COLOR: tuple[int, int, int] = (245, 245, 240)

CAR_COLOR: tuple[int, int, int] = (211, 58, 58)
CAR_WINDOW_COLOR: tuple[int, int, int] = (39, 57, 78)
CAR_SHADOW_COLOR: tuple[int, int, int] = (24, 25, 27)
CAR_BORDER_RADIUS: int = 12
CAR_WINDOW_MARGIN_X: int = 10
CAR_WINDOW_HEIGHT: int = 20
CAR_WINDOW_TOP: int = 18
CAR_WINDOW_BOTTOM_OFFSET: int = 24
CAR_SHADOW_OFFSET: tuple[int, int] = (4, 6)

OBSTACLE_COLOR: tuple[int, int, int] = (232, 148, 42)
OBSTACLE_BORDER_COLOR: tuple[int, int, int] = (96, 54, 10)

HUD_BACKGROUND: tuple[int, int, int] = (18, 20, 24)
HUD_BORDER: tuple[int, int, int] = (210, 210, 210)
HUD_TEXT_COLOR: tuple[int, int, int] = (240, 240, 240)
HUD_WARNING_COLOR: tuple[int, int, int] = (255, 76, 76)
HUD_FONT_SIZE: int = 24
HUD_LARGE_FONT_SIZE: int = 36
HUD_MARGIN: int = 14
HUD_LINE_HEIGHT: int = 28
HUD_PANEL_PADDING: int = 10
HUD_PANEL_WIDTH: int = 290
HUD_PANEL_BORDER_WIDTH: int = 2
