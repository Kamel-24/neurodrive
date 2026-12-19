import math
import random
import gymnasium as gym
from gymnasium import spaces
import numpy as np
import pygame

from stage1_highway import (
    AGENT_COLOR,
    AGENT_GLASS,
    CAR_H,
    CAR_W,
    EDGE_LINE_COLOR,
    FPS,
    HEIGHT,
    LANE_LINE_COLOR,
    LANE_WIDTH,
    NUM_LANES,
    OBSTACLE_COLOR,
    OBSTACLE_GLASS,
    OUTSIDE_COLOR,
    ROAD_COLOR,
    ROAD_LEFT,
    ROAD_RIGHT,
    ROAD_WIDTH,
    WIDTH,
    draw_cone,
    draw_rounded_car,
)

# Sensor angles are perfectly symmetric (right = left) - 7 sensors
SENSOR_ANGLES = [-75.0, -50.0, -25.0, 0.0, 25.0, 50.0, 75.0]
NUM_SENSORS = len(SENSOR_ANGLES)
# Observation layout:
# [7 front sensors] + [left side distance] + [right side distance] + [x_offset] + [vx] + [speed]
IDX_SIDE_L = NUM_SENSORS
IDX_SIDE_R = NUM_SENSORS + 1
IDX_X = NUM_SENSORS + 2
IDX_VX = NUM_SENSORS + 3
IDX_SPEED = NUM_SENSORS + 4
OBS_DIM = NUM_SENSORS + 5
SIDE_RANGE = 90.0  # max side distance we measure (pixels)
MAX_VX = 5.2
MIN_SPEED = 4.0      # minimum allowed speed (was 2.5, and the car kept slowing down to dodge obstacles)
MAX_SPEED = 6.5      # was 7.5: high speed reduces reaction time, which caused the collisions
SPAWN_DISTANCE = 280.0  # obstacles spawn based on distance traveled, not time


class HighwayRLEnv(gym.Env):
    metadata = {"render_modes": ["human"], "render_fps": FPS}

    def __init__(self, render_mode=None, max_steps=1500, show_sensors=True):
        super().__init__()
        self.render_mode = render_mode
        self.max_steps = max_steps
        self.show_sensors = show_sensors

        self.sensor_angles = SENSOR_ANGLES
        self.sensor_max_range = 300.0  # longer range = earlier sight of obstacles

        obs_dim = OBS_DIM
        # x_offset and vx are in the range [-1, 1] (signed) so the direction is clear to the network
        low = np.array([0.0] * (NUM_SENSORS + 2) + [-1.0, -1.0, 0.0], dtype=np.float32)
        high = np.ones(obs_dim, dtype=np.float32)
        self.observation_space = spaces.Box(low=low, high=high, dtype=np.float32)

        # 0: nothing | 1: left | 2: right | 3: faster | 4: slower
        self.action_space = spaces.Discrete(5)

        self.screen = None
        self.clock = None
        self.font = None

        self.player_rect = None
        self._x_float = 0.0
        self.vx = 0.0
        self.speed = 5.0
        self.base_speed = 5.0
        self.scroll_offset = 0.0
        self.obstacles = []
        self.sensor_readings = []
        self.side_clear = (SIDE_RANGE, SIDE_RANGE)
        self.spawn_timer = 0
        self.steps = 0
        self.score = 0.0
        self.crashed = False
        self.crash_timer = 0
        self.reset_requested = False

    def _lane_center_x(self, lane_idx):
        return ROAD_LEFT + (lane_idx + 0.5) * LANE_WIDTH

    def _spawn_obstacle(self):
        lane = random.randint(0, NUM_LANES - 1)
        kind = random.choices(["car", "cone"], weights=[0.65, 0.35])[0]

        if kind == "car":
            w, h = CAR_W, CAR_H
            x = int(self._lane_center_x(lane) - w // 2)
            y = -h - 20
            speed = random.uniform(2.0, 4.2)
        else:
            w, h = 34, 34
            x = int(self._lane_center_x(lane) - w // 2)
            y = -h - 20
            speed = 0.0

        rect = pygame.Rect(x, y, w, h)

        for obs in self.obstacles:
            same_lane = abs(obs["rect"].centerx - rect.centerx) < (LANE_WIDTH * 0.6)
            if same_lane and obs["rect"].colliderect(rect.inflate(10, 260)):
                return

        self.obstacles.append({"kind": kind, "rect": rect, "speed": speed})

    def _compute_sensors(self):
        origin_x = float(self.player_rect.centerx)
        origin_y = float(self.player_rect.top + 8)
        step_size = 6.0

        readings = []
        endpoints = []

        for angle_deg in self.sensor_angles:
            rad = math.radians(angle_deg - 90.0)
            dist = 0.0
            hit_x, hit_y = origin_x, origin_y
            hit_something = False

            while dist < self.sensor_max_range:
                dist += step_size
                px = origin_x + math.cos(rad) * dist
                py = origin_y + math.sin(rad) * dist
                hit_x, hit_y = px, py

                if px <= ROAD_LEFT or px >= ROAD_RIGHT or py <= 0 or py >= HEIGHT:
                    hit_something = True
                    break

                for obs in self.obstacles:
                    r = obs["rect"]
                    # Closed bounds (<=) so the sensor is perfectly symmetric left/right
                    if r.left <= px <= r.right and r.top <= py <= r.bottom:
                        hit_something = True
                        break

                if hit_something:
                    break

            norm_dist = min(1.0, max(0.0, dist / self.sensor_max_range))
            readings.append(norm_dist)
            endpoints.append((int(hit_x), int(hit_y), hit_something))

        self.sensor_readings = endpoints
        return np.array(readings, dtype=np.float32)

    def _compute_side_clearance(self):
        """
        Side clearance (left/right) between the car and the nearest obstacle beside it, or the wall.
        The front sensors can't see cars passing beside you (blind spot), and this was
        the cause of side collisions when the car steered toward a car beside it.
        """
        p = self.player_rect
        left = float(p.left - ROAD_LEFT)
        right = float(ROAD_RIGHT - p.right)
        top_y = p.top - 25     # look a little ahead to anticipate movement
        bottom_y = p.bottom + 10
        for ob in self.obstacles:
            r = ob["rect"]
            if r.bottom < top_y or r.top > bottom_y:
                continue
            if r.right <= p.left:
                left = min(left, float(p.left - r.right))
            elif r.left >= p.right:
                right = min(right, float(r.left - p.right))
            else:
                left = 0.0
                right = 0.0
        self.side_clear = (left, right)
        return (
            float(np.clip(left / SIDE_RANGE, 0.0, 1.0)),
            float(np.clip(right / SIDE_RANGE, 0.0, 1.0)),
        )

    def _get_obs(self):
        sensors = self._compute_sensors()
        side_l, side_r = self._compute_side_clearance()

        # Bias fix: the position is now signed and centered on the middle of the road (0 = center,
        # -1 = touching the left edge, +1 = touching the right edge). Previously the left part was clipped,
        # so the car was "blind" on the left side while the right side was clear.
        road_center = (ROAD_LEFT + ROAD_RIGHT) / 2.0
        half_range = (ROAD_WIDTH - CAR_W) / 2.0
        x_offset = np.clip((self.player_rect.centerx - road_center) / half_range, -1.0, 1.0)

        vx_norm = np.clip(self.vx / MAX_VX, -1.0, 1.0)
        norm_speed = np.clip((self.speed - MIN_SPEED) / (MAX_SPEED - MIN_SPEED), 0.0, 1.0)

        extras = np.array([side_l, side_r, x_offset, vx_norm, norm_speed], dtype=np.float32)
        return np.concatenate([sensors, extras]).astype(np.float32)

    def reset(self, seed=None, options=None):
        super().reset(seed=seed)
        if seed is not None:
            random.seed(seed)
            np.random.seed(seed)

        # Always start in the middle lane (1)
        start_x = int(self._lane_center_x(1) - CAR_W // 2)
        start_y = HEIGHT - CAR_H - 90
        self.player_rect = pygame.Rect(start_x, start_y, CAR_W, CAR_H)
        self._x_float = float(start_x)
        self.vx = 0.0
        self.speed = self.base_speed
        self.scroll_offset = 0.0
        self.obstacles = []
        self.spawn_timer = 0.0
        self.steps = 0
        self.score = 0.0
        self.crashed = False
        self.crash_timer = 0
        self.reset_requested = False

        obs = self._get_obs()
        if self.render_mode == "human":
            self.render()

        return obs, {}

    def step(self, action):
        action = int(action)

        if self.crashed:
            self.crash_timer += 1
            obs = self._get_obs()
            if self.render_mode == "human":
                self.render()
            should_reset = self.reset_requested or (self.crash_timer >= int(FPS * 1.2))
            return obs, 0.0, True, False, {
                "score": self.score,
                "steps": self.steps,
                "crashed": True,
                "should_reset": should_reset,
            }

        self.steps += 1
        reward = 0.0
        terminated = False
        truncated = False

        steer = 0.0
        if action == 1:
            steer = -1.0
        elif action == 2:
            steer = 1.0
        elif action == 3:
            self.speed = min(MAX_SPEED, self.speed + 0.3)
        elif action == 4:
            self.speed = max(MIN_SPEED, self.speed - 0.3)

        target_vx = steer * MAX_VX
        self.vx += (target_vx - self.vx) * 0.25
        if steer == 0.0 and abs(self.vx) < 0.08:
            self.vx = 0.0

        # Fix: int(round()) made slow movements get lost; we use fractional accumulation
        # applied symmetrically to the left and right
        self._x_float += self.vx
        self.player_rect.x = int(math.floor(self._x_float + 0.5))

        self.scroll_offset = (self.scroll_offset + self.speed) % 60
        self.score += self.speed * 0.05

        # Progress reward: proportional to speed (slowness now costs reward)
        reward += 0.07 + 0.03 * (self.speed - MIN_SPEED) / (MAX_SPEED - MIN_SPEED)

        if self.player_rect.left <= ROAD_LEFT + 4 or self.player_rect.right >= ROAD_RIGHT - 4:
            terminated = True
            self.crashed = True
            self.crash_timer = 0
            reward = -25.0

        # Spawn by distance: if the car slows down, obstacles don't increase (prevents crowding)
        self.spawn_timer += self.speed
        if self.spawn_timer >= SPAWN_DISTANCE:
            self.spawn_timer = 0.0
            self._spawn_obstacle()

        self.obstacles.sort(key=lambda o: o["rect"].bottom, reverse=True)
        min_gap = 28

        for i, obs in enumerate(self.obstacles):
            dy = max(1, int(round(self.speed - obs["speed"] * 0.5)))
            obs["rect"].y += dy

            for ahead in self.obstacles[:i]:
                same_lane = abs(ahead["rect"].centerx - obs["rect"].centerx) < (LANE_WIDTH * 0.6)
                if same_lane and obs["rect"].bottom + min_gap > ahead["rect"].top:
                    obs["rect"].bottom = ahead["rect"].top - min_gap

        remaining = []
        hitbox = self.player_rect.inflate(-6, -8)
        for obs in self.obstacles:
            if obs["rect"].top > HEIGHT + 40:
                continue

            if not terminated and hitbox.colliderect(obs["rect"].inflate(-4, -4)):
                terminated = True
                self.crashed = True
                self.crash_timer = 0
                reward = -25.0

            remaining.append(obs)

        self.obstacles = remaining

        obs = self._get_obs()

        if not terminated:
            sensors = obs[:NUM_SENSORS]
            min_sensor = float(np.min(sensors))
            if min_sensor < 0.25:
                reward -= 0.3 * (0.25 - min_sensor)

            # Small reward when the road ahead is open (the middle sensor)
            front = float(sensors[NUM_SENSORS // 2])
            reward += 0.03 * front

            # Penalty when a car is very close on the side (prevents side collisions)
            min_side = min(float(obs[IDX_SIDE_L]), float(obs[IDX_SIDE_R]))
            if min_side < 0.2:
                reward -= 0.12 * (0.2 - min_side) / 0.2

            # Penalty for high speed with a close obstacle ahead: teaches braking before danger
            speed_frac = (self.speed - MIN_SPEED) / (MAX_SPEED - MIN_SPEED)
            if front < 0.6:
                reward -= 0.2 * speed_frac * (0.6 - front) / 0.6

            # Very small penalty on continuous steering to prevent drifting toward one side
            if steer != 0.0:
                reward -= 0.004

            dist_left = self.player_rect.left - ROAD_LEFT
            dist_right = ROAD_RIGHT - self.player_rect.right
            edge_margin = 45.0
            if dist_left < edge_margin:
                reward -= 0.25 * ((edge_margin - dist_left) / edge_margin)
            elif dist_right < edge_margin:
                reward -= 0.25 * ((edge_margin - dist_right) / edge_margin)
            else:
                road_center = (ROAD_LEFT + ROAD_RIGHT) / 2.0
                center_dist = abs(self.player_rect.centerx - road_center) / (ROAD_WIDTH / 2.0)
                reward += 0.02 * (1.0 - min(1.0, center_dist))

        if not terminated and self.steps >= self.max_steps:
            truncated = True

        if self.render_mode == "human":
            self.render()

        info = {
            "score": self.score,
            "steps": self.steps,
            "crashed": self.crashed,
            "should_reset": False,
        }
        return obs, float(reward), terminated, truncated, info

    def render(self):
        if self.screen is None:
            pygame.init()
            pygame.display.set_caption("NeuroDrive - Stage 2: Sensors & Gymnasium Env")
            self.screen = pygame.display.set_mode((WIDTH, HEIGHT))
            self.clock = pygame.time.Clock()
            self.font = pygame.font.SysFont("arial", 20, bold=True)

        for event in pygame.event.get():
            if event.type == pygame.QUIT:
                self.close()
                return False
            if event.type == pygame.KEYDOWN and event.key == pygame.K_r:
                self.reset_requested = True

        if self.screen is None:
            return False

        self.screen.fill(OUTSIDE_COLOR)

        road_rect = pygame.Rect(ROAD_LEFT, 0, ROAD_WIDTH, HEIGHT)
        pygame.draw.rect(self.screen, ROAD_COLOR, road_rect)

        pygame.draw.line(self.screen, EDGE_LINE_COLOR, (ROAD_LEFT, 0), (ROAD_LEFT, HEIGHT), 4)
        pygame.draw.line(self.screen, EDGE_LINE_COLOR, (ROAD_RIGHT, 0), (ROAD_RIGHT, HEIGHT), 4)

        dash_h = 30
        gap_h = 30
        period = dash_h + gap_h
        for lane_idx in range(1, NUM_LANES):
            x = int(ROAD_LEFT + lane_idx * LANE_WIDTH)
            y = -period + int(self.scroll_offset)
            while y < HEIGHT:
                pygame.draw.line(
                    self.screen,
                    LANE_LINE_COLOR,
                    (x, y),
                    (x, min(HEIGHT, y + dash_h)),
                    4,
                )
                y += period

        for obs in self.obstacles:
            if obs["kind"] == "car":
                draw_rounded_car(self.screen, obs["rect"], OBSTACLE_COLOR, OBSTACLE_GLASS)
            elif obs["kind"] == "cone":
                draw_cone(self.screen, obs["rect"])

        draw_rounded_car(
            self.screen,
            self.player_rect,
            AGENT_COLOR,
            AGENT_GLASS,
            crashed=self.crashed,
        )

        if self.show_sensors and self.sensor_readings:
            origin = (self.player_rect.centerx, self.player_rect.top + 8)
            for hx, hy, hit_flag in self.sensor_readings:
                ray_color = (255, 80, 80) if hit_flag else (80, 235, 140)
                pygame.draw.line(self.screen, ray_color, origin, (hx, hy), 2)
                pygame.draw.circle(self.screen, ray_color, (hx, hy), 4)

        if self.show_sensors:
            cy = self.player_rect.centery
            lx, rx = self.player_rect.left, self.player_rect.right
            sl, sr = self.side_clear
            sl, sr = min(sl, SIDE_RANGE), min(sr, SIDE_RANGE)
            pygame.draw.line(self.screen, (90, 170, 255), (lx, cy), (lx - sl, cy), 2)
            pygame.draw.line(self.screen, (90, 170, 255), (rx, cy), (rx + sr, cy), 2)

        hud_text = f"Score: {int(self.score)} | Steps: {self.steps}"
        if self.crashed:
            hud_text += " | CRASHED! Resetting..."
        surf = self.font.render(hud_text, True, (245, 245, 245))
        self.screen.blit(surf, (14, 12))

        pygame.display.flip()
        self.clock.tick(FPS)
        return True

    def close(self):
        if self.screen is not None:
            pygame.quit()
            self.screen = None


if __name__ == "__main__":
    env = HighwayRLEnv(render_mode="human", show_sensors=True)
    obs, _ = env.reset(seed=42)
    print("Initial Observation:", np.round(obs, 3))

    while True:
        action = env.action_space.sample()
        obs, reward, terminated, truncated, info = env.step(action)
        if env.screen is None:
            break
        if truncated or info.get("should_reset", False):
            obs, _ = env.reset()

    env.close()