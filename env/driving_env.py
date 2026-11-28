"""Gymnasium environment for NeuroDrive (Part 3).

Observation (Box(11,), float32, [0,1]) in fixed order:
    0..6  ray_0..ray_6 at angles -90,-60,-30,0,30,60,90 deg (0 touch, 1 clear)
    7     speed      = car.speed / MAX_SPEED
    8     lane       = car.normalized_lane (0 leftmost .. 1 rightmost)
    9     light      = traffic_light.light_value (0 green/none, 0.5 yellow, 1 red)
    10    stop_dist  = traffic_light.normalized_stop_distance(player_front_y)

Action: Discrete(9), action = steer * 3 + speed
    steer: 0 left, 1 stay, 2 right
    speed: 0 brake, 1 hold, 2 accelerate

Termination: terminated=True on collision or off_road.
Truncation:  truncated=True when episode reaches MAX_EPISODE_STEPS.
If both would occur, terminated takes priority.
"""

from __future__ import annotations

import numbers
from typing import Any, Callable

import gymnasium as gym
import numpy as np
import pygame
from gymnasium import spaces

from .config import (
    DEFAULT_LEVEL,
    HUD_BACKGROUND,
    HUD_BORDER,
    HUD_FONT_SIZE,
    HUD_LINE_HEIGHT,
    HUD_MARGIN,
    HUD_PANEL_BORDER_WIDTH,
    HUD_PANEL_PADDING,
    HUD_PANEL_WIDTH,
    HUD_TEXT_COLOR,
    HUD_WARNING_COLOR,
    MAX_EPISODE_STEPS,
    MAX_SPEED,
    NUM_ACTIONS,
    NUM_RAYS,
    PLACEHOLDER_COLLISION_PENALTY,
    PLACEHOLDER_SPEED_REWARD_SCALE,
    SCREEN_HEIGHT,
    SCREEN_WIDTH,
)
from .game_core import Simulation
from .sensors import RaySensor, draw_rays

RewardFn = Callable[[dict[str, Any], dict[str, Any], int, bool], float]


def _default_placeholder_reward(
    prev_info: dict[str, Any],
    info: dict[str, Any],
    action: int,
    terminated: bool,
) -> float:
    """TEMPORARY Part 3 reward. Part 4 replaces this via reward_fn hook."""
    reward = PLACEHOLDER_SPEED_REWARD_SCALE * (float(info["speed"]) / MAX_SPEED)
    if bool(info["collision"]) or bool(info["off_road"]):
        reward += PLACEHOLDER_COLLISION_PENALTY
    return float(reward)


class DrivingEnv(gym.Env[np.ndarray, int]):
    """Gymnasium wrapper around the NeuroDrive Simulation."""

    metadata = {"render_modes": ["human", "rgb_array"], "render_fps": 60}

    def __init__(
        self,
        level: str = DEFAULT_LEVEL,
        render_mode: str | None = None,
        seed: int = 0,
        reward_fn: RewardFn | None = None,
    ) -> None:
        super().__init__()
        if render_mode not in (None, "human", "rgb_array"):
            raise ValueError("render_mode must be None, 'human', or 'rgb_array'")

        self.level_name = level.lower()
        self.render_mode = render_mode
        self._init_seed = int(seed)
        self.reward_fn: RewardFn = (
            reward_fn if reward_fn is not None else _default_placeholder_reward
        )

        self.observation_space = spaces.Box(
            low=0.0, high=1.0, shape=(NUM_RAYS + 4,), dtype=np.float32
        )
        self.action_space = spaces.Discrete(NUM_ACTIONS)

        sim_render = "human" if render_mode == "human" else None
        self.sim = Simulation(render_mode=sim_render, seed=self._init_seed, level=self.level_name)
        self.sensor = RaySensor()

        self.steps = 0
        self.total_reward = 0.0
        self.last_reward = 0.0
        self._episode_done = False
        self._last_info: dict[str, Any] = {}

        # Own RNG for episode seeding when reset(seed=None) is called.
        self._episode_rng = np.random.default_rng(self._init_seed)

    # ------------------------------------------------------------------
    # Gymnasium API
    # ------------------------------------------------------------------
    def reset(
        self,
        *,
        seed: int | None = None,
        options: dict[str, Any] | None = None,
    ) -> tuple[np.ndarray, dict[str, Any]]:
        super().reset(seed=seed)
        if seed is not None:
            sim_seed = int(seed)
            self._episode_rng = np.random.default_rng(sim_seed)
        else:
            # Consecutive episodes differ but are reproducible from constructor seed.
            sim_seed = int(self._episode_rng.integers(0, 2**31 - 1))

        sim_info = self.sim.reset(seed=sim_seed)
        self.steps = 0
        self.total_reward = 0.0
        self.last_reward = 0.0
        self._episode_done = False
        obs = self._get_obs()
        info = self._build_info(sim_info, terminated=False, truncated=False)
        self._last_info = dict(info)
        return obs, info

    def step(
        self, action: int | np.integer
    ) -> tuple[np.ndarray, float, bool, bool, dict[str, Any]]:
        if self._episode_done:
            raise RuntimeError(
                "Episode is done. Call reset() before step(). "
                "This follows the project's Part 3 convention."
            )

        action_int = self._normalize_action(action)
        prev_info = dict(self._last_info)
        sim_info = self.sim.step(action_int)
        self.steps += 1

        terminated = bool(sim_info["collision"] or sim_info["off_road"])
        truncated = bool(self.steps >= MAX_EPISODE_STEPS and not terminated)

        info = self._build_info(sim_info, terminated=terminated, truncated=truncated)
        reward = float(self.reward_fn(prev_info, info, action_int, terminated))
        self.last_reward = reward
        self.total_reward += reward
        self._episode_done = bool(terminated or truncated)
        self._last_info = dict(info)

        obs = self._get_obs()
        return obs, reward, terminated, truncated, info

    def render(self) -> np.ndarray | None:
        if self.render_mode == "human":
            self._render_human()
            return None
        if self.render_mode == "rgb_array":
            return self._render_rgb_array()
        return None

    def close(self) -> None:
        self.sim.close()

    # ------------------------------------------------------------------
    # Observation / info helpers
    # ------------------------------------------------------------------
    def _normalize_action(self, action: int | np.integer) -> int:
        if isinstance(action, numbers.Integral):
            value = int(action)
        elif isinstance(action, np.ndarray):
            if action.size != 1:
                raise ValueError("action array must have size 1")
            value = int(action.item())
        else:
            raise TypeError(f"Unsupported action type: {type(action)!r}")
        if not 0 <= value < NUM_ACTIONS:
            raise ValueError(f"action must be in [0, {NUM_ACTIONS - 1}], got {value}")
        return value

    def _player_front_y(self) -> float:
        return float(self.sim.car.y - self.sim.car.height / 2.0)

    def _get_obs(self) -> np.ndarray:
        car = self.sim.car
        front_y = self._player_front_y()
        rays = self.sensor.scan(
            car.x, car.y, self.sim.get_all_obstacle_rects(), self.sim.road
        )
        obs = np.empty(NUM_RAYS + 4, dtype=np.float32)
        obs[0:NUM_RAYS] = rays
        obs[NUM_RAYS] = np.float32(car.normalized_speed)
        obs[NUM_RAYS + 1] = np.float32(car.normalized_lane)
        obs[NUM_RAYS + 2] = np.float32(self.sim.traffic_light.light_value)
        obs[NUM_RAYS + 3] = np.float32(
            self.sim.traffic_light.normalized_stop_distance(front_y)
        )
        return np.clip(obs, 0.0, 1.0).astype(np.float32)

    def _build_info(
        self, sim_info: dict[str, Any], *, terminated: bool, truncated: bool
    ) -> dict[str, Any]:
        info = dict(sim_info)
        info["steps"] = int(self.steps)
        info["terminated"] = bool(terminated)
        info["truncated"] = bool(truncated)
        info["is_success"] = False
        # Contract keys always present with expected types.
        info["collision"] = bool(sim_info["collision"])
        info["off_road"] = bool(sim_info["off_road"])
        info["red_violation"] = bool(sim_info["red_violation"])
        info["distance"] = float(sim_info["distance"])
        info["speed"] = float(sim_info["speed"])
        info["light"] = str(sim_info["light"])
        info["stopped_properly"] = bool(sim_info["stopped_properly"])
        info["road_free"] = not (
            bool(sim_info["collision"]) or bool(sim_info["off_road"])
        )
        return info

    # ------------------------------------------------------------------
    # Rendering helpers
    # ------------------------------------------------------------------
    def _ensure_human_surface(self) -> pygame.Surface:
        if self.sim.screen is None:
            pygame.display.init()
            pygame.font.init()
            self.sim.screen = pygame.display.set_mode((SCREEN_WIDTH, SCREEN_HEIGHT))
            self.sim.render_mode = "human"
        pygame.display.set_caption(f"NeuroDrive - {self.level_name}")
        return self.sim.screen

    def _draw_hud(self, surface: pygame.Surface) -> None:
        if not pygame.font.get_init():
            pygame.font.init()
        font = pygame.font.Font(None, HUD_FONT_SIZE)
        lines = [
            f"Step: {self.steps}/{MAX_EPISODE_STEPS}",
            f"Speed: {self.sim.car.speed:5.1f} px/s",
            f"Light: {self.sim.traffic_light.light}",
            f"Reward: {self.last_reward:+.3f}",
            f"Total: {self.total_reward:+.2f}",
        ]
        panel = pygame.Rect(
            HUD_MARGIN,
            HUD_MARGIN,
            HUD_PANEL_WIDTH,
            HUD_PANEL_PADDING * 2 + HUD_LINE_HEIGHT * len(lines),
        )
        pygame.draw.rect(surface, HUD_BACKGROUND, panel)
        pygame.draw.rect(surface, HUD_BORDER, panel, width=HUD_PANEL_BORDER_WIDTH)
        for i, text in enumerate(lines):
            color = HUD_TEXT_COLOR
            if "collision" in text.lower():
                color = HUD_WARNING_COLOR
            rendered = font.render(text, True, color)
            surface.blit(rendered, (panel.x + HUD_PANEL_PADDING, panel.y + HUD_PANEL_PADDING + i * HUD_LINE_HEIGHT))

    def _render_scene(self, surface: pygame.Surface) -> None:
        self.sim.draw(surface)
        draw_rays(
            surface,
            self.sim.car.x,
            self.sim.car.y,
            self.sensor.last_hits,
            self.sensor.last_distances,
        )
        self._draw_hud(surface)

    def _render_human(self) -> None:
        surface = self._ensure_human_surface()
        self._render_scene(surface)
        pygame.display.flip()

    def _render_rgb_array(self) -> np.ndarray:
        # Offscreen render; does not require a display window.
        surface = pygame.Surface((SCREEN_WIDTH, SCREEN_HEIGHT))
        # Make sure sensor hits correspond to current state.
        if self._last_info == {}:
            self._get_obs()
        self._render_scene(surface)
        arr = pygame.surfarray.array3d(surface)
        return np.transpose(arr, (1, 0, 2)).astype(np.uint8)
