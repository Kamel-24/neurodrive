"""Shared configuration for NeuroDrive.

Part 1 keeps this file deliberately small. Part 2 can extend it with level
definitions (Easy / Medium / Hard), traffic parameters, and obstacle settings.
All gameplay-relevant values live here so the simulation logic stays free of
magic numbers.
"""

from __future__ import annotations

from typing import TypedDict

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
HUD_PANEL_WIDTH: int = 340
HUD_PANEL_BORDER_WIDTH: int = 2

# ---------------------------------------------------------------------------
# Part 2: traffic
# ---------------------------------------------------------------------------
TRAFFIC_CAR_WIDTH: int = 58
TRAFFIC_CAR_HEIGHT: int = 100
TRUCK_WIDTH: int = 72
TRUCK_HEIGHT: int = 156
TRAFFIC_SPAWN_MARGIN: float = 140.0
TRAFFIC_DESPAWN_MARGIN: float = 140.0
TRAFFIC_FOLLOW_GAP: float = 22.0
TRAFFIC_MIN_APPROACH_SPEED: float = 12.0

# Shared spawning / safe-path settings.
SPAWN_MAX_ATTEMPTS: int = 20
SPAWN_RETRY_STEPS: int = 3
# Predictive spawn safety horizon. At the slowest realistic player speed
# (~40 px/s), an object needs ~ (SCREEN_HEIGHT + 2*SPAWN_MARGIN) / 40 / DT
# ~= 1500 steps to cross the relevant region. Use a long horizon so that
# slow-player/stop-go convergence is caught. The grid check is vectorized;
# 3600 steps (60s at 60Hz) covers worst-case on-screen coexistence.
SPAWN_HORIZON_STEPS: int = 3600
SAFE_PATH_MAX_REMOVALS: int = 4

# ---------------------------------------------------------------------------
# Part 2: obstacles
# ---------------------------------------------------------------------------
CONE_WIDTH: int = 28
CONE_HEIGHT: int = 34
BOX_WIDTH: int = 64
BOX_HEIGHT: int = 64
STOPPED_CAR_WIDTH: int = CAR_WIDTH
STOPPED_CAR_HEIGHT: int = CAR_HEIGHT
OBSTACLE_SPAWN_MARGIN: float = 140.0
OBSTACLE_DESPAWN_MARGIN: float = 140.0

# ---------------------------------------------------------------------------
# Part 2: traffic light
# ---------------------------------------------------------------------------
LIGHT_SPAWN_OFFSET: float = 120.0
LIGHT_DESPAWN_MARGIN: float = 80.0
LIGHT_STOP_DISTANCE_MAX: float = 900.0
STOPPED_SPEED_THRESHOLD: float = 5.0
STOP_LINE_THICKNESS: int = 10
STOP_LINE_BORDER_WIDTH: int = 2
LIGHT_HOUSING_WIDTH: int = 30
LIGHT_HOUSING_HEIGHT: int = 88
LIGHT_CIRCLE_RADIUS: int = 9
LIGHT_SYMBOL_OFFSET_X: float = 38.0
LIGHT_STATES: tuple[str, ...] = ("green", "yellow", "red")
LIGHT_NONE: str = "none"
LIGHT_VALUES: dict[str, float] = {"green": 0.0, "yellow": 0.5, "red": 1.0}
VIOLATION_MESSAGE_STEPS: int = 120

# ---------------------------------------------------------------------------
# Part 2: colors
# ---------------------------------------------------------------------------
TRAFFIC_CAR_COLOR: tuple[int, int, int] = (56, 112, 190)
TRAFFIC_TRUCK_COLOR: tuple[int, int, int] = (120, 126, 138)
TRAFFIC_WINDOW_COLOR: tuple[int, int, int] = (30, 40, 55)
TRAFFIC_SHADOW_COLOR: tuple[int, int, int] = (24, 25, 27)
TRAFFIC_BORDER_RADIUS: int = 10

CONE_COLOR: tuple[int, int, int] = (238, 120, 34)
CONE_STRIPE_COLOR: tuple[int, int, int] = (245, 245, 235)
BOX_COLOR: tuple[int, int, int] = (150, 100, 55)
BOX_BORDER_COLOR: tuple[int, int, int] = (82, 52, 24)
STOPPED_CAR_COLOR: tuple[int, int, int] = (120, 124, 132)
STOPPED_CAR_WINDOW_COLOR: tuple[int, int, int] = (40, 50, 65)

STOP_LINE_COLOR: tuple[int, int, int] = (245, 245, 240)
STOP_LINE_BORDER_COLOR: tuple[int, int, int] = (30, 30, 30)
LIGHT_HOUSING_COLOR: tuple[int, int, int] = (22, 22, 24)
LIGHT_OFF_COLOR: tuple[int, int, int] = (55, 55, 58)
LIGHT_GREEN_COLOR: tuple[int, int, int] = (40, 220, 90)
LIGHT_YELLOW_COLOR: tuple[int, int, int] = (250, 200, 40)
LIGHT_RED_COLOR: tuple[int, int, int] = (245, 55, 55)

# ---------------------------------------------------------------------------
# Part 3: sensors / Gymnasium env
# ---------------------------------------------------------------------------
NUM_RAYS: int = 7
RAY_ANGLES_DEG: tuple[float, ...] = (-90.0, -60.0, -30.0, 0.0, 30.0, 60.0, 90.0)
# Capped so rays do not "see" above the visible screen. The runtime safe-path
# guard may remove objects above y=0; rects are also clipped to the screen area
# before ray tests. 580 px covers from the player to near the top edge.
RAY_MAX_RANGE: float = 580.0
MAX_EPISODE_STEPS: int = 2000

# Temporary placeholder reward (Part 4 replaces via DrivingEnv reward_fn hook).
PLACEHOLDER_SPEED_REWARD_SCALE: float = 0.1
PLACEHOLDER_COLLISION_PENALTY: float = -10.0

# ---------------------------------------------------------------------------
# Level definitions
# ---------------------------------------------------------------------------
class TrafficLevel(TypedDict):
    enabled: bool
    max_cars: int
    spawn_interval_steps: tuple[int, int]
    speed_range: tuple[float, float]
    truck_probability: float
    truck_speed_factor: float


class ObstacleLevel(TypedDict):
    enabled: bool
    spawn_interval_steps: tuple[int, int]
    type_weights: dict[str, float]


class TrafficLightLevel(TypedDict):
    enabled: bool
    green_steps: int
    yellow_steps: int
    red_steps: int
    spawn_distance_range: tuple[float, float]


class LevelConfig(TypedDict):
    name: str
    traffic: TrafficLevel
    obstacles: ObstacleLevel
    traffic_light: TrafficLightLevel
    min_spawn_gap: float
    safe_band_height: float


LEVELS: dict[str, LevelConfig] = {
    "easy": {
        "name": "Easy",
        "traffic": {
            "enabled": True,
            "max_cars": 3,
            "spawn_interval_steps": (90, 150),
            "speed_range": (100.0, 150.0),
            "truck_probability": 0.10,
            "truck_speed_factor": 0.80,
        },
        "obstacles": {
            "enabled": False,
            "spawn_interval_steps": (160, 260),
            "type_weights": {"cone": 0.4, "box": 0.4, "stopped_car": 0.2},
        },
        "traffic_light": {
            "enabled": False,
            "green_steps": 180,
            "yellow_steps": 60,
            "red_steps": 180,
            "spawn_distance_range": (900.0, 1400.0),
        },
        "min_spawn_gap": 220.0,
        "safe_band_height": 200.0,
    },
    "medium": {
        "name": "Medium",
        "traffic": {
            "enabled": True,
            "max_cars": 6,
            "spawn_interval_steps": (40, 85),
            "speed_range": (70.0, 180.0),
            "truck_probability": 0.20,
            "truck_speed_factor": 0.75,
        },
        "obstacles": {
            "enabled": True,
            "spawn_interval_steps": (60, 110),
            "type_weights": {"cone": 0.4, "box": 0.4, "stopped_car": 0.2},
        },
        "traffic_light": {
            "enabled": False,
            "green_steps": 180,
            "yellow_steps": 60,
            "red_steps": 180,
            "spawn_distance_range": (900.0, 1400.0),
        },
        "min_spawn_gap": 200.0,
        "safe_band_height": 220.0,
    },
    "hard": {
        "name": "Hard",
        "traffic": {
            "enabled": True,
            "max_cars": 8,
            "spawn_interval_steps": (40, 80),
            "speed_range": (60.0, 220.0),
            "truck_probability": 0.25,
            "truck_speed_factor": 0.70,
        },
        "obstacles": {
            "enabled": True,
            "spawn_interval_steps": (90, 150),
            "type_weights": {"cone": 0.3, "box": 0.4, "stopped_car": 0.3},
        },
        "traffic_light": {
            "enabled": True,
            "green_steps": 150,
            "yellow_steps": 50,
            "red_steps": 170,
            "spawn_distance_range": (900.0, 1400.0),
        },
        "min_spawn_gap": 180.0,
        "safe_band_height": 240.0,
    },
}

DEFAULT_LEVEL: str = "easy"
LEVEL_NAMES: tuple[str, ...] = tuple(LEVELS)


def get_level_config(level_name: str) -> LevelConfig:
    """Return a level config, raising a clear error for unknown names."""
    key = level_name.lower()
    if key not in LEVELS:
        choices = ", ".join(LEVEL_NAMES)
        raise ValueError(f"unknown level {level_name!r}; choose from {choices}")
    return LEVELS[key]

