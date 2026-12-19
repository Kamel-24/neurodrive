import random
import pygame

# 1. Window settings and colors
WIDTH, HEIGHT = 540, 820
FPS = 60

OUTSIDE_COLOR = (24, 28, 34)
ROAD_COLOR = (44, 48, 56)
LANE_LINE_COLOR = (235, 238, 242)
EDGE_LINE_COLOR = (180, 188, 198)

AGENT_COLOR = (235, 64, 68)       # red (the RL agent's car)
AGENT_GLASS = (28, 32, 38)

OBSTACLE_COLOR = (255, 148, 54)   # orange (other cars)
OBSTACLE_GLASS = (28, 32, 38)

CONE_COLOR = (255, 120, 20)       # road cone
CONE_STRIPE = (245, 245, 245)

# 2. Road dimensions (3 lanes)
ROAD_WIDTH = 330
ROAD_LEFT = (WIDTH - ROAD_WIDTH) // 2
ROAD_RIGHT = ROAD_LEFT + ROAD_WIDTH
NUM_LANES = 3
LANE_WIDTH = ROAD_WIDTH / NUM_LANES

CAR_W, CAR_H = 54, 96


def draw_rounded_car(screen, rect, body_color, glass_color, crashed=False):
    fill = (180, 30, 35) if crashed else body_color
    border = (20, 22, 26)

    pygame.draw.rect(screen, fill, rect, border_radius=12)
    pygame.draw.rect(screen, border, rect, width=2, border_radius=12)

    glass_w = int(rect.width * 0.66)
    glass_h = int(rect.height * 0.24)
    glass_x = rect.centerx - glass_w // 2
    glass_y = rect.y + int(rect.height * 0.20)
    glass_rect = pygame.Rect(glass_x, glass_y, glass_w, glass_h)
    pygame.draw.rect(screen, glass_color, glass_rect, border_radius=5)


def draw_cone(screen, rect):
    top_pt = (rect.centerx, rect.top + 3)
    left_pt = (rect.left + 4, rect.bottom - 3)
    right_pt = (rect.right - 4, rect.bottom - 3)
    pygame.draw.polygon(screen, CONE_COLOR, [top_pt, left_pt, right_pt])
    pygame.draw.polygon(screen, (20, 22, 26), [top_pt, left_pt, right_pt], width=2)

    stripe_y = rect.centery + 3
    pygame.draw.line(
        screen,
        CONE_STRIPE,
        (rect.left + 9, stripe_y),
        (rect.right - 9, stripe_y),
        3,
    )


class HighwaySim:
    def __init__(self):
        self.reset()

    def lane_center_x(self, lane_idx):
        return ROAD_LEFT + (lane_idx + 0.5) * LANE_WIDTH

    def reset(self):
        start_x = self.lane_center_x(1) - CAR_W // 2
        start_y = HEIGHT - CAR_H - 90
        self.player_rect = pygame.Rect(start_x, start_y, CAR_W, CAR_H)
        self.vx = 0.0
        self.scroll_offset = 0.0
        self.road_speed = 5.0
        self.obstacles = []
        self.spawn_timer = 0
        self.crashed = False
        self.score = 0

    def spawn_obstacle(self):
        lane = random.randint(0, NUM_LANES - 1)
        kind = random.choices(["car", "cone"], weights=[0.65, 0.35])[0]

        if kind == "car":
            w, h = CAR_W, CAR_H
            x = int(self.lane_center_x(lane) - w // 2)
            y = -h - 20
            speed = random.uniform(2.0, 4.2)
        else:  # cone
            w, h = 34, 34
            x = int(self.lane_center_x(lane) - w // 2)
            y = -h - 20
            speed = 0.0

        rect = pygame.Rect(x, y, w, h)

        # Prevent overlap with any obstacle in the same lane or very close to it
        for obs in self.obstacles:
            same_lane = abs(obs["rect"].centerx - rect.centerx) < (LANE_WIDTH * 0.6)
            if same_lane and obs["rect"].colliderect(rect.inflate(10, 280)):
                return

        self.obstacles.append({"kind": kind, "rect": rect, "speed": speed})

    def update(self, keys):
        if self.crashed:
            return

        steer = 0.0
        if keys[pygame.K_LEFT] or keys[pygame.K_a]:
            steer -= 1.0
        if keys[pygame.K_RIGHT] or keys[pygame.K_d]:
            steer += 1.0

        speed_boost = 0.0
        if keys[pygame.K_UP] or keys[pygame.K_w]:
            speed_boost = 2.5
        elif keys[pygame.K_DOWN] or keys[pygame.K_s]:
            speed_boost = -2.0

        target_vx = steer * 5.2
        self.vx += (target_vx - self.vx) * 0.22
        if abs(steer) == 0 and abs(self.vx) < 0.08:
            self.vx = 0.0

        self.player_rect.x += int(round(self.vx))

        current_road_speed = max(2.5, self.road_speed + speed_boost)
        self.scroll_offset = (self.scroll_offset + current_road_speed) % 60
        self.score += current_road_speed * 0.05

        if self.player_rect.left <= ROAD_LEFT + 4 or self.player_rect.right >= ROAD_RIGHT - 4:
            self.crashed = True
            return

        self.spawn_timer += 1
        if self.spawn_timer >= 60:
            self.spawn_timer = 0
            self.spawn_obstacle()

        # Sort obstacles from bottom to top and stop one obstacle from catching up to another in the same lane
        self.obstacles.sort(key=lambda o: o["rect"].bottom, reverse=True)
        min_gap = 32

        remaining = []
        hitbox = self.player_rect.inflate(-6, -8)

        for i, obs in enumerate(self.obstacles):
            dy = max(1, int(round(current_road_speed - obs["speed"] * 0.5)))
            obs["rect"].y += dy

            for ahead in self.obstacles[:i]:
                same_lane = abs(ahead["rect"].centerx - obs["rect"].centerx) < (LANE_WIDTH * 0.6)
                if same_lane and obs["rect"].bottom + min_gap > ahead["rect"].top:
                    obs["rect"].bottom = ahead["rect"].top - min_gap

            if obs["rect"].top > HEIGHT + 40:
                continue

            obs_hitbox = obs["rect"].inflate(-4, -4)
            if hitbox.colliderect(obs_hitbox):
                self.crashed = True

            remaining.append(obs)

        self.obstacles = remaining

    def draw(self, screen, font):
        screen.fill(OUTSIDE_COLOR)

        road_rect = pygame.Rect(ROAD_LEFT, 0, ROAD_WIDTH, HEIGHT)
        pygame.draw.rect(screen, ROAD_COLOR, road_rect)

        pygame.draw.line(screen, EDGE_LINE_COLOR, (ROAD_LEFT, 0), (ROAD_LEFT, HEIGHT), 4)
        pygame.draw.line(screen, EDGE_LINE_COLOR, (ROAD_RIGHT, 0), (ROAD_RIGHT, HEIGHT), 4)

        dash_h = 30
        gap_h = 30
        period = dash_h + gap_h
        for lane_idx in range(1, NUM_LANES):
            x = int(ROAD_LEFT + lane_idx * LANE_WIDTH)
            y = -period + int(self.scroll_offset)
            while y < HEIGHT:
                pygame.draw.line(
                    screen,
                    LANE_LINE_COLOR,
                    (x, y),
                    (x, min(HEIGHT, y + dash_h)),
                    4,
                )
                y += period

        for obs in self.obstacles:
            if obs["kind"] == "car":
                draw_rounded_car(screen, obs["rect"], OBSTACLE_COLOR, OBSTACLE_GLASS)
            elif obs["kind"] == "cone":
                draw_cone(screen, obs["rect"])

        draw_rounded_car(
            screen,
            self.player_rect,
            AGENT_COLOR,
            AGENT_GLASS,
            crashed=self.crashed,
        )

        info_txt = f"Score: {int(self.score)}"
        if self.crashed:
            info_txt += "  |  CRASHED! Press [R]"
        surf = font.render(info_txt, True, (245, 245, 245))
        screen.blit(surf, (16, 14))


def main():
    pygame.init()
    screen = pygame.display.set_mode((WIDTH, HEIGHT))
    pygame.display.set_caption("NeuroDrive - Highway Stage 1")
    clock = pygame.time.Clock()
    font = pygame.font.SysFont("arial", 22, bold=True)

    sim = HighwaySim()
    running = True

    while running:
        for event in pygame.event.get():
            if event.type == pygame.QUIT:
                running = False
            if event.type == pygame.KEYDOWN and event.key == pygame.K_r:
                sim.reset()

        keys = pygame.key.get_pressed()
        sim.update(keys)
        sim.draw(screen, font)

        pygame.display.flip()
        clock.tick(FPS)

    pygame.quit()


if __name__ == "__main__":
    main()