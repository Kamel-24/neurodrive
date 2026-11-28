# NeuroDrive

A 2D top-down highway driving simulator that will later be used as a
Gymnasium + Stable-Baselines3 reinforcement-learning environment.

This repository currently contains **Part 1: Game Engine and Physics** only.
Parts 2-5 (traffic, obstacles, sensors, Gymnasium env, rewards, training,
evaluation) are intentionally not implemented yet, but the Part 1 API is
designed so they can be added without changing the engine.

## Project layout

```text
neurodrive/
├── env/
│   ├── __init__.py
│   ├── config.py          # shared constants (Part 2 will extend)
│   ├── road.py            # Part 1: road geometry + scrolling
│   ├── car.py             # Part 1: player car + collision helper
│   └── game_core.py       # Part 1: fixed-timestep Simulation
├── train/                 # Part 4/5 placeholder package
├── eval/                  # Part 5 placeholder package
├── models/  logs/  results/
├── play.py                # Part 1: manual keyboard driving
├── benchmark_headless.py  # Part 1: headless steps/sec benchmark
├── requirements.txt
└── README.md
```

## Setup

Python 3.10+ is required. Part 1 itself only needs `pygame` and `numpy`.

```bash
cd neurodrive
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

`gymnasium`, `stable-baselines3`, `matplotlib`, `pandas`, and `tensorboard`
are included for Parts 2-5 and are not imported by the Part 1 engine.

## Run Part 1

```bash
cd neurodrive
python play.py
```

Controls:

| Key | Action |
| --- | --- |
| Left / Right | Change one lane |
| Up | Accelerate |
| Down | Brake |
| R | Restart |
| Esc | Quit |

The HUD shows speed, lane, distance, and a red `COLLISION` / `OFF ROAD`
message when the episode ends. Lane changes are smooth; a new steering command
is ignored until the current lane change finishes. Speed is clamped to
`[MIN_SPEED, MAX_SPEED]`.

### Temporary test obstacles

`play.py` creates three static test rectangles in `_temporary_obstacles()`.
They are explicitly marked **TEMPORARY**. Start in the middle lane and steer
left or right to drive into one and verify collision detection. Delete that
helper when the Part 2 obstacle/traffic managers are added.

### Headless benchmark

```bash
cd neurodrive
python benchmark_headless.py --steps 100000
```

The benchmark uses `render_mode=None`, never opens a window, runs random
Discrete(9) actions from a seeded numpy Generator, and prints steps/second.
It also prints `Display initialized: False` to confirm that no pygame display
was created.

## Coordinate system and the fixed player position

The player car **never moves vertically**. Its `y` is fixed at
`PLAYER_Y` (screen space), and forward movement is represented by:

1. `Road.scroll_offset` advancing with the player's speed.
2. Future traffic/obstacle objects moving downward at the relative speed.

Therefore, Part 2 and Part 3 objects should be positioned in **screen
coordinates relative to the fixed player position**, not in a world
coordinate that moves the player. A traffic car that is "ahead" starts at a
smaller screen `y` and moves down as the player advances.

All physics and collision logic use screen-space `pygame.Rect`s. Drawing is
never required for simulation.

## Fixed-timestep core

`Simulation.step()` advances exactly one `DT = 1 / FPS` timestep. The manual
loop uses an accumulator and calls `step()` zero or more times per rendered
frame, so physics does not depend on rendering speed.

`render_mode=None` is fully headless. The SDL video/audio drivers are set to
`dummy` defensively, but no display is initialized and `render()` does
nothing. `render_mode="human"` creates the pygame window and enables
`render()`.

All randomness is held in `Simulation.rng`, a seeded
`numpy.random.Generator`. Passing a seed to `reset(seed=...)` re-seeds it;
calling `reset()` without a seed continues the existing random stream.

## Action encoding

The action space is `Discrete(9)`:

```text
action = steer * 3 + speed_cmd

steer:     0 = left, 1 = stay, 2 = right
speed_cmd: 0 = brake, 1 = hold, 2 = accelerate
```

| action | steer | speed |
| ---: | :---: | :---: |
| 0 | left | brake |
| 1 | left | hold |
| 2 | left | accelerate |
| 3 | stay | brake |
| 4 | stay | hold |
| 5 | stay | accelerate |
| 6 | right | brake |
| 7 | right | hold |
| 8 | right | accelerate |

Use either `decode_action(action)` or `Car.decode_action(action)` to get
`(steer, speed_cmd)`.

## Public API for Parts 2 and 3

### `Road` (`env/road.py`)

```python
Road(
    num_lanes: int = NUM_LANES,
    lane_width: int = LANE_WIDTH,
    screen_width: int = SCREEN_WIDTH,
    screen_height: int = SCREEN_HEIGHT,
)
```

| Member | Description |
| --- | --- |
| `num_lanes` | Number of lanes. |
| `lane_width` | Width of one lane in pixels. |
| `scroll_offset` | Scrolling dash offset in pixels, modulo `DASH_PERIOD`. |
| `lane_center_x(lane_index) -> float` | Center x of a lane. Raises `IndexError` if invalid. |
| `road_left_x() -> float` | Left road edge. |
| `road_right_x() -> float` | Right road edge. |
| `get_lane_from_x(x) -> int` | Lane containing x, clamped to valid lanes. |
| `is_off_road(rect) -> bool` | True if a rect crosses either road edge. |
| `reset() -> None` | Reset scroll offset. |
| `update(speed, dt) -> None` | Advance scrolling. Logic only. |
| `draw(surface) -> None` | Render road. Never needed headless. |

The road is centered on the screen. For the default 3 lanes, the road spans
x = 120 to 840 with lane centers at 240, 480, and 720.

### `Car` (`env/car.py`)

```python
Car(road: Road, lane: int | None = None, initial_speed: float = INITIAL_SPEED)
```

| Member | Description |
| --- | --- |
| `x`, `y` | Screen position. `y` stays at `PLAYER_Y`. |
| `speed` | Forward speed in pixels/second, clamped to `[MIN_SPEED, MAX_SPEED]`. |
| `current_lane` | Lane the car started in / most recently completed. |
| `target_lane` | Destination lane during a lane change. |
| `width`, `height` | Collision size. |
| `normalized_speed -> float` | `speed / MAX_SPEED`, in `[0, 1]`. |
| `normalized_lane -> float` | Continuous lateral position, 0 = leftmost center, 1 = rightmost center. |
| `is_changing_lane -> bool` | True while moving between lane centers. |
| `apply_action(steer, speed_cmd) -> None` | Request controls for the next `update`. Steering is ignored mid-change; speed is accepted. |
| `update(dt) -> None` | Integrate speed and lateral movement. Logic only. |
| `get_rect() -> pygame.Rect` | Collision rectangle centered on the car. |
| `reset(lane=None) -> None` | Reset to center lane (or a given lane). |
| `draw(surface) -> None` | Render car. Never needed headless. |
| `Car.decode_action(action) -> (steer, speed_cmd)` | Static helper. |

Speed commands are consumed by the next `update()` and then revert to
`SPEED_HOLD`, so callers must apply an action every timestep (as `Simulation`
and the manual loop do).

### Collision helpers (`env/car.py`)

```python
decode_action(action: int) -> tuple[int, int]
check_collision(player_rect, list_of_rects) -> bool
```

`check_collision` uses `pygame.Rect.colliderect` and returns on the first
intersection. Off-road checking is separate via `Road.is_off_road(rect)`.

### `Simulation` (`env/game_core.py`)

```python
Simulation(
    render_mode: str | None = None,
    seed: int | None = None,
    obstacles: Sequence[pygame.Rect] | None = None,
)
```

| Member | Description |
| --- | --- |
| `road`, `car` | Owned `Road` and `Car`. |
| `obstacles` | Current list of collision rectangles. |
| `rng` | Seeded `numpy.random.Generator`. |
| `distance` | Total pixels travelled this episode. |
| `collision`, `off_road`, `done` | Terminal state flags. |
| `reset(seed=None) -> info` | Reset episode. Re-seeds only when `seed` is given. |
| `step(action_or_inputs) -> info` | Advance exactly one fixed timestep. Accepts an int 0-8 or `(steer, speed_cmd)`. |
| `set_obstacles(rects)`, `add_obstacle(rect)`, `clear_obstacles()` | Manage collision rects. |
| `draw(surface) -> None` | Draw road, obstacles, car. |
| `render() -> None` | Draw and flip, only when `render_mode="human"`. |
| `close() -> None` | Release the display if one was created. |

`step()` returns:

```python
{
    "collision": bool,   # hit an obstacle
    "off_road": bool,    # car rect crossed a road edge
    "distance": float,   # pixels travelled this episode
    "speed": float,      # current speed, px/s
    "lane": int,         # current_lane
    "target_lane": int,  # target_lane
    "done": bool,        # collision or off_road
}
```

Once `done` is true, further `step()` calls are no-ops until `reset()`. This
lets a manual game freeze on the crash screen and lets an RL wrapper end the
episode cleanly.

## Integration notes for later parts

- **Part 2 traffic/obstacles:** update their screen `y` by relative speed and
  pass their rectangles to `Simulation.set_obstacles()` (or build a manager
  that returns rects). Traffic lights and sensors can use `Road` geometry
  methods directly.
- **Part 3 sensors:** cast rays in screen space against the same obstacle
  rectangles. Keep the simulation headless and only call `draw()`/`render()`
  in human mode.
- **Part 3 Gymnasium env:** wrap `Simulation`. Map `Discrete(9)` directly to
  `step(action)`, use `info["done"]` for termination, and call
  `reset(seed=...)` from `DrivingEnv.reset`.
- **Part 4 rewards:** consume `info` fields plus car state (`speed`,
  `normalized_lane`, etc.). No engine changes are required.

## Quick verification

```bash
cd neurodrive
python benchmark_headless.py --steps 100000
```

Expected output includes `Display initialized: False` and a steps/sec number
well above the several-thousand-steps/sec target on a normal machine.
