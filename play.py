"""Manual keyboard driving for NeuroDrive Part 1.

Controls:
    Left / Right arrows : change lane
    Up arrow            : accelerate
    Down arrow          : brake
    R                   : restart
    Esc                 : quit
"""

from __future__ import annotations

import pygame

from env.config import (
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
    MAX_FRAME_TIME,
    MAX_STEPS_PER_FRAME,
    OBSTACLE_HEIGHT,
    OBSTACLE_WIDTH,
    PLAYER_Y,
    SCREEN_HEIGHT,
    SCREEN_WIDTH,
    SPEED_ACCELERATE,
    SPEED_BRAKE,
    SPEED_HOLD,
    STEER_LEFT,
    STEER_RIGHT,
    STEER_STAY,
)
from env.game_core import Simulation
from env.road import Road


def _temporary_obstacles(road: Road) -> list[pygame.Rect]:
    """TEMPORARY Part 1 test boxes. Delete when Part 2 obstacles land.

    These are static screen-space rectangles (not scrolling traffic). Start in
    the middle lane and steer left or right to test collision detection.
    """
    specs: tuple[tuple[int, int], ...] = (
        (0, 360),
        (2, round(PLAYER_Y) - 10),
        (0, round(PLAYER_Y) + 40),
    )
    obstacles: list[pygame.Rect] = []
    for lane, center_y in specs:
        rect = pygame.Rect(0, 0, OBSTACLE_WIDTH, OBSTACLE_HEIGHT)
        rect.center = (round(road.lane_center_x(lane)), center_y)
        obstacles.append(rect)
    return obstacles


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
) -> None:
    panel_height = HUD_PANEL_PADDING * 2 + HUD_LINE_HEIGHT * 3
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
        "Arrows: drive   R: restart   Esc: quit",
        font,
        HUD_TEXT_COLOR,
        (HUD_MARGIN, SCREEN_HEIGHT - HUD_MARGIN - HUD_LINE_HEIGHT),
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


def main() -> None:
    """Run the manual driving loop."""
    sim = Simulation(render_mode="human", seed=0)
    sim.set_obstacles(_temporary_obstacles(sim.road))
    assert sim.screen is not None

    clock = pygame.time.Clock()
    font = pygame.font.Font(None, HUD_FONT_SIZE)
    large_font = pygame.font.Font(None, HUD_LARGE_FONT_SIZE)

    accumulator = 0.0
    pending_steer = STEER_STAY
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
                        sim.reset(seed=0)
                        accumulator = 0.0
                        pending_steer = STEER_STAY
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
                sim.step((steer, speed_cmd))
                accumulator -= DT
                steps += 1
                if sim.done:
                    accumulator = 0.0
                    break

            sim.draw(sim.screen)
            _draw_hud(sim.screen, sim, font, large_font)
            pygame.display.flip()
    finally:
        sim.close()
        pygame.quit()


if __name__ == "__main__":
    main()
