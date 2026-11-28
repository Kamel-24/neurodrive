"""Manual keyboard driving for NeuroDrive.

Controls:
    Left / Right arrows : change lane
    Up arrow            : accelerate
    Down arrow          : brake
    1 / 2 / 3           : switch level and restart
    R                   : restart
    Esc                 : quit
"""

from __future__ import annotations

import argparse

import pygame

from env.config import (
    DEFAULT_LEVEL,
    DT,
    FPS,
    HUD_BACKGROUND,
    HUD_BORDER,
    HUD_FONT_SIZE,
    HUD_LARGE_FONT_SIZE,
    HUD_LINE_HEIGHT,
    HUD_MARGIN,
    HUD_PANEL_BORDER_WIDTH,
    HUD_PANEL_PADDING,
    HUD_PANEL_WIDTH,
    HUD_TEXT_COLOR,
    HUD_WARNING_COLOR,
    LEVEL_NAMES,
    LIGHT_GREEN_COLOR,
    LIGHT_RED_COLOR,
    LIGHT_YELLOW_COLOR,
    MAX_FRAME_TIME,
    MAX_STEPS_PER_FRAME,
    SCREEN_HEIGHT,
    SCREEN_WIDTH,
    SPEED_ACCELERATE,
    SPEED_BRAKE,
    SPEED_HOLD,
    STEER_LEFT,
    STEER_RIGHT,
    STEER_STAY,
    VIOLATION_MESSAGE_STEPS,
)
from env.game_core import Simulation
from env.sensors import RaySensor, draw_rays


def _draw_text(
    surface: pygame.Surface,
    text: str,
    font: pygame.font.Font,
    color: tuple[int, int, int],
    position: tuple[int, int],
    center: bool = False,
) -> None:
    rendered = font.render(text, True, color)
    rect = rendered.get_rect()
    if center:
        rect.center = position
    else:
        rect.topleft = position
    surface.blit(rendered, rect)


def _draw_hud(
    surface: pygame.Surface,
    sim: Simulation,
    font: pygame.font.Font,
    large_font: pygame.font.Font,
    violation_timer: int,
) -> None:
    line_count = 6
    panel_height = HUD_PANEL_PADDING * 2 + HUD_LINE_HEIGHT * line_count
    panel = pygame.Rect(HUD_MARGIN, HUD_MARGIN, HUD_PANEL_WIDTH, panel_height)
    pygame.draw.rect(surface, HUD_BACKGROUND, panel)
    pygame.draw.rect(surface, HUD_BORDER, panel, width=HUD_PANEL_BORDER_WIDTH)

    x = panel.x + HUD_PANEL_PADDING
    y = panel.y + HUD_PANEL_PADDING
    _draw_text(
        surface,
        f"Speed: {sim.car.speed:,.0f} px/s",
        font,
        HUD_TEXT_COLOR,
        (x, y),
    )
    lane_text = f"Lane: {sim.car.current_lane + 1} / {sim.road.num_lanes}"
    if sim.car.is_changing_lane:
        lane_text += f" -> {sim.car.target_lane + 1}"
    _draw_text(
        surface,
        lane_text,
        font,
        HUD_TEXT_COLOR,
        (x, y + HUD_LINE_HEIGHT),
    )
    _draw_text(
        surface,
        f"Distance: {sim.distance:,.0f} px",
        font,
        HUD_TEXT_COLOR,
        (x, y + HUD_LINE_HEIGHT * 2),
    )
    _draw_text(
        surface,
        f"Level: {sim.level['name']} (1/2/3)",
        font,
        HUD_TEXT_COLOR,
        (x, y + HUD_LINE_HEIGHT * 3),
    )

    light = sim.traffic_light.light
    light_color = {
        "green": LIGHT_GREEN_COLOR,
        "yellow": LIGHT_YELLOW_COLOR,
        "red": LIGHT_RED_COLOR,
    }.get(light, HUD_TEXT_COLOR)
    _draw_text(
        surface,
        f"Light: {light}",
        font,
        light_color,
        (x, y + HUD_LINE_HEIGHT * 4),
    )
    visible_removals = getattr(sim, "visible_safe_path_removals", 0)
    _draw_text(
        surface,
        f"Safe-path: {sim.safe_path_removals}  Visible: {visible_removals}",
        font,
        HUD_WARNING_COLOR if visible_removals else HUD_TEXT_COLOR,
        (x, y + HUD_LINE_HEIGHT * 5),
    )

    _draw_text(
        surface,
        "1/2/3: level   R: restart   Esc: quit",
        font,
        HUD_TEXT_COLOR,
        (HUD_MARGIN, SCREEN_HEIGHT - HUD_MARGIN - HUD_LINE_HEIGHT),
    )

    if violation_timer > 0:
        _draw_text(
            surface,
            "RED LIGHT VIOLATION",
            large_font,
            HUD_WARNING_COLOR,
            (SCREEN_WIDTH // 2, SCREEN_HEIGHT // 2 - HUD_LINE_HEIGHT * 4),
            center=True,
        )

    if sim.collision or sim.off_road:
        if sim.collision and sim.off_road:
            message = "COLLISION / OFF ROAD"
        elif sim.collision:
            message = "COLLISION"
        else:
            message = "OFF ROAD"
        _draw_text(
            surface,
            message,
            large_font,
            HUD_WARNING_COLOR,
            (SCREEN_WIDTH // 2, SCREEN_HEIGHT // 2 - HUD_LINE_HEIGHT * 2),
            center=True,
        )
        _draw_text(
            surface,
            "Press R to restart",
            font,
            HUD_TEXT_COLOR,
            (SCREEN_WIDTH // 2, SCREEN_HEIGHT // 2),
            center=True,
        )


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="NeuroDrive manual driving")
    parser.add_argument(
        "--level",
        choices=LEVEL_NAMES,
        default=DEFAULT_LEVEL,
        help="starting level (default: easy)",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=0,
        help="random seed (default: 0)",
    )
    parser.add_argument(
        "--show-rays",
        action="store_true",
        help="draw Part 3 sensor rays",
    )
    return parser.parse_args()


def main() -> None:
    """Run the manual driving loop."""
    args = parse_args()
    sim = Simulation(
        render_mode="human",
        seed=args.seed,
        level=args.level,
    )
    assert sim.screen is not None

    clock = pygame.time.Clock()
    font = pygame.font.Font(None, HUD_FONT_SIZE)
    large_font = pygame.font.Font(None, HUD_LARGE_FONT_SIZE)
    sensor = RaySensor() if args.show_rays else None

    level_keys = {
        pygame.K_1: "easy",
        pygame.K_2: "medium",
        pygame.K_3: "hard",
    }
    accumulator = 0.0
    pending_steer = STEER_STAY
    violation_timer = 0
    running = True

    try:
        while running:
            frame_dt = min(clock.tick(FPS) / 1000.0, MAX_FRAME_TIME)

            for event in pygame.event.get():
                if event.type == pygame.QUIT:
                    running = False
                elif event.type == pygame.KEYDOWN:
                    if event.key == pygame.K_ESCAPE:
                        running = False
                    elif event.key == pygame.K_r:
                        sim.reset(seed=args.seed)
                        accumulator = 0.0
                        pending_steer = STEER_STAY
                        violation_timer = 0
                    elif event.key in level_keys:
                        sim.set_level(level_keys[event.key])
                        accumulator = 0.0
                        pending_steer = STEER_STAY
                        violation_timer = 0
                    elif event.key == pygame.K_LEFT:
                        pending_steer = STEER_LEFT
                    elif event.key == pygame.K_RIGHT:
                        pending_steer = STEER_RIGHT

            keys = pygame.key.get_pressed()
            if keys[pygame.K_UP]:
                speed_cmd = SPEED_ACCELERATE
            elif keys[pygame.K_DOWN]:
                speed_cmd = SPEED_BRAKE
            else:
                speed_cmd = SPEED_HOLD

            accumulator += frame_dt
            steps = 0
            while accumulator >= DT and steps < MAX_STEPS_PER_FRAME:
                steer = pending_steer
                pending_steer = STEER_STAY
                info = sim.step((steer, speed_cmd))
                accumulator -= DT
                steps += 1
                if info["red_violation"]:
                    violation_timer = VIOLATION_MESSAGE_STEPS
                elif violation_timer > 0:
                    violation_timer -= 1
                if sim.done:
                    accumulator = 0.0
                    break

            sim.draw(sim.screen)
            if sensor is not None:
                distances = sensor.scan(
                    sim.car.x, sim.car.y, sim.get_all_obstacle_rects(), sim.road
                )
                draw_rays(
                    sim.screen, sim.car.x, sim.car.y, sensor.last_hits, distances
                )
            _draw_hud(sim.screen, sim, font, large_font, violation_timer)
            pygame.display.flip()
    finally:
        sim.close()
        pygame.quit()


if __name__ == "__main__":
    main()
