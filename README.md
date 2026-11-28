# NeuroDrive

A 2D top-down highway driving simulator designed as a Gymnasium +
Stable-Baselines3 reinforcement-learning environment.

**Part 1 (Game Engine and Physics)** and **Part 2 (Traffic, Obstacles, and
Traffic Light)** are implemented. Parts 3-5 (sensors, Gymnasium env, rewards,
training, evaluation) are intentionally not implemented yet, but the public API
is designed so they can be added without changing the engine.

## Project layout

```text
neurodrive/
├── env/
│   ├── __init__.py
│   ├── config.py          # shared constants + level definitions
│   ├── road.py            # Part 1: road geometry + scrolling
│   ├── car.py             # Part 1: player car + collision helper
│   ├── game_core.py       # Part 1/2: fixed-timestep Simulation
│   ├── traffic.py         # Part 2: traffic cars + spawn/safe-path helpers
│   ├── obstacles.py       # Part 2: static obstacles
│   └── traffic_light.py   # Part 2: traffic light state machine
├── train/                 # Part 4/5 placeholder package
├── eval/                  # Part 5 placeholder package
├── models/  logs/  results/
├── play.py                # manual keyboard driving
├── benchmark_headless.py  # headless steps/sec benchmark
├── test_part1.py
├── test_part2.py
├── requirements.txt
└── README.md
```

## Setup

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

## Run

Manual driving:

```bash
python play.py --level easy
python play.py --level medium
python play.py --level hard
python play.py --level hard --seed 42
```

Controls:

- `Left / Right`: change lane
- `Up`: accelerate
- `Down`: brake
- `1 / 2 / 3`: switch level and restart
- `R`: restart
- `Esc`: quit

Headless benchmark (no window):

```bash
python benchmark_headless.py --steps 100000 --level easy
python benchmark_headless.py --steps 100000 --level medium
python benchmark_headless.py --steps 100000 --level hard
```

Tests:

```bash
python test_part1.py
python test_part2.py
```

## Levels

All level parameters live in `env/config.py` under `LEVELS`. Each level can
enable/disable traffic, obstacles, and traffic lights independently.

| Level | Traffic | Obstacles | Traffic light | Notes |
|---|---:|---:|---:|---|
| Easy | on | off | off | few cars, similar speeds |
| Medium | on | on | off | more/varied traffic, cones/boxes/stopped cars |
| Hard | on | on | on | dense traffic, obstacles, GREEN/YELLOW/RED cycle |

## World model (relative motion)

The player stays at a fixed screen `y` (`PLAYER_Y` in `config.py`). Forward
motion is represented by scrolling the road and moving world objects down the
screen by `player_speed * dt`.

- **Static world objects** (obstacles, stop line): move down by
  `player_speed * dt`.
- **Traffic cars**: have their own world speed; their screen `y` changes by
  `(player_speed - car_speed) * dt`. Slower cars approach the player; faster
  cars move upward relative to the player.
- Objects spawn above the screen and are removed once they leave the bottom
  (with a margin).

All speeds are pixels/second and `dt` is the fixed simulation timestep from
`config.py` (`DT = 1/FPS`).

## Part 2 public API

### `TrafficCar` (`env/traffic.py`)

- `TrafficCar(lane, x, y, speed, width, height, vehicle_type)`
- Fields: `lane`, `x`, `y`, `speed`, `width`, `height`, `vehicle_type`
- `update(dt, player_speed) -> None`: moves by `(player_speed - speed) * dt`.
- `get_rect() -> pygame.Rect`: collision rectangle.
- `draw(surface) -> None`: rendering only.

### `TrafficManager` (`env/traffic.py`)

- `TrafficManager(road, level, rng=None)`
- `reset(rng) -> None`: clears cars and attaches a seeded Generator.
- `update(dt, player_speed, other_rects=()) -> None`: moves cars, applies a
  simple same-lane following rule, removes off-screen cars, and spawns new cars.
- `get_rects() -> list[pygame.Rect]`: collision rects for Part 3 raycasts.
- `remove_car(car) -> None`: used by the runtime safe-path guard.
- `draw(surface) -> None`
- `cars`: current `TrafficCar` objects.

Traffic spawn uses the level's `speed_range` and `truck_probability`. Spawned
speeds are capped below the current player speed when possible so spawned cars
approach; at very low player speeds normal world speeds are allowed.

### `Obstacle` / `ObstacleManager` (`env/obstacles.py`)

`Obstacle` fields: `obstacle_type` (`"cone" | "box" | "stopped_car"`), `lane`,
`x`, `y`, `width`, `height`.

- `update(dt, player_speed) -> None`: moves down by `player_speed * dt`.
- `get_rect() -> pygame.Rect`
- `draw(surface) -> None`

`ObstacleManager`:

- `ObstacleManager(road, level, rng=None)`
- `reset(rng) -> None`
- `update(dt, player_speed, other_rects=()) -> None`
- `get_rects() -> list[pygame.Rect]`
- `remove_obstacle(obstacle) -> None`
- `draw(surface) -> None`
- `obstacles`: current `Obstacle` objects.

Obstacle spawning is paused while `player_speed <= 0` to avoid piling static
objects above a stopped car.

### `TrafficLight` (`env/traffic_light.py`)

- `TrafficLight(road, level, rng=None)`
- `reset(rng) -> None`
- `update(dt, player_speed, player_front_y) -> None`
- `draw(surface) -> None`

Properties / queries:

- `state`: `"green" | "yellow" | "red" | "none"`
- `light`: same as state for active/disabled light (`"none"` when disabled).
- `light_value`: `0.0` green/none, `0.5` yellow, `1.0` red (Part 3 observation).
- `has_active_light`
- `stop_line_y`
- `passed_line`
- `red_violation`: `True` only on the step the player's front crosses the stop
  line while red.
- `stopped_properly`: `True` only once per red phase when the player is near
  zero speed before reaching the stop line.
- `has_stopped_for_red`: latched for the current red phase.
- `distance_to_stop_line(player_front_y) -> float`: raw pixels,
  `player_front_y - stop_line_y`; negative after passing; `0.0` when inactive.
- `normalized_stop_distance(player_front_y) -> float`: `0` at/near the line,
  clipped to `1` far away, and `1` when there is no active light or the line
  has been passed.

The light cycles in simulation steps: `GREEN -> YELLOW -> RED -> GREEN`.
Durations and spawn distance range come from the level config. Only one light
is active at a time. When `traffic_light.enabled` is false, the light stays in
the neutral disabled state.

### Safe-path helpers (`env/traffic.py`)

- `is_spawn_safe(road, lane, y, height, existing_rects, min_gap, band_height) -> bool`
- `find_blocked_band(road, rects, band_height) -> tuple | None`
- `all_lanes_blocked(road, rects, band_height) -> bool`

## Simulation API (Part 1 preserved, Part 2 extended)

```python
from env.game_core import Simulation

sim = Simulation(render_mode=None, seed=42, level="hard")
info = sim.reset(seed=42)
info = sim.step(4)                  # Discrete(9)
info = sim.step((1, 2))             # (steer, speed_cmd)
rects = sim.get_all_obstacle_rects()
light = sim.traffic_light
sim.close()
```

`Simulation` constructor:

```python
Simulation(render_mode=None, seed=None, obstacles=None, level="easy")
```

Key methods/properties:

- `reset(seed=None) -> info`
- `step(action_or_inputs) -> info`
- `get_all_obstacle_rects() -> list[pygame.Rect]`: traffic + obstacles + legacy
  extra obstacles.
- `set_level(level_name) -> None`: rebuilds managers and resets.
- `traffic`, `obstacle_manager`, `traffic_light`
- Legacy Part 1 helpers preserved: `set_obstacles`, `add_obstacle`,
  `clear_obstacles`, `obstacles`.

`reset(seed)` seeds one master `numpy.random.Generator` and derives three child
generators (traffic, obstacles, light) via `rng.integers(...)`, keeping random
streams reproducible and separated.

## Info dict

`step()` and `reset()` return:

| Key | Type | Meaning |
|---|---|---|
| `collision` | `bool` | traffic/obstacle collision (Part 1 meaning preserved) |
| `off_road` | `bool` | player left the road |
| `distance` | `float` | cumulative forward distance in pixels |
| `speed` | `float` | current player speed (px/s) |
| `lane` | `int` | current lane index |
| `target_lane` | `int` | target lane index |
| `done` | `bool` | `collision or off_road` |
| `red_violation` | `bool` | crossed stop line on red this step |
| `light` | `str` | `"green"`, `"yellow"`, `"red"`, or `"none"` |
| `stopped_properly` | `bool` | stopped before red line once this red phase |

## Safe-path guarantee

**Spawn-time guarantee:** `is_spawn_safe` rejects a spawn if adding the object
would make the same lane too close (`min_spawn_gap`) or make every lane occupied
within the configured `safe_band_height` vertical band. Both `TrafficManager`
and `ObstacleManager` use this rule and pass the other manager's rects as
`other_rects`.

**Runtime guard:** because traffic cars move at different speeds, a band that
was safe at spawn time can close later. After each step, `Simulation` checks for
a fully blocked band and removes the lowest traffic car in that band as a
last-resort invariant keeper (then obstacles only if needed). Removals are
counted in `Simulation.safe_path_removals`.

**Honest limitation:** the guarantee is enforced for the managed traffic and
obstacle rects returned by `get_all_obstacle_rects()`, using the configured band
height. It does not model future player steering around off-screen objects; it
ensures there is at least one lane not occupied in every checked vertical band.
Legacy extra `Simulation.obstacles` rectangles are included in collision/safety
checks but are not spawned by the Part 2 managers.

## Benchmarks

Measured on this machine with `python benchmark_headless.py --steps 100000 --level ...`
(headless, includes physics, managers, light, collisions, resets):

| Level | Steps/sec | Resets | Safe-path removals |
|---|---:|---:|---:|
| Easy | ~123,000 | 0 | 0 |
| Medium | ~18,600 | 0 | 159 |
| Hard | ~18,100 | 0 | 133 |

## Part 1 compatibility / changes

Part 1 APIs were kept intact. The small changes made for Part 2 are:

- `env/config.py`: extended with level configs, traffic/obstacle/light
  constants, and `get_level_config`; no Part 1 constant renamed or removed.
- `env/game_core.py`: `Simulation` gained optional `level` argument (default
  `"easy"`), Part 2 managers, `set_level`, `get_all_obstacle_rects`, and extra
  info keys. Existing Part 1 methods/keys/behavior remain.
- `play.py`: replaced temporary Part 1 rectangles with real Part 2 managers and
  added `--level`, `--seed`, level switching, and light/violation HUD.
- `benchmark_headless.py`: added `--level`.
- `env/__init__.py`: exports new Part 2 classes.

## Known limitations / handoff notes

- The traffic-light stop line uses the player front bumper crossing the line.
  `distance_to_stop_line` is `player_front_y - stop_line_y` (positive when the
  line is ahead on screen, negative after passing).
- The runtime safe-path guard removes objects when relative traffic motion closes
  a band. This preserves the invariant but can occasionally remove a visible car.
- Traffic spawn is intentionally conservative when the player is moving so cars
  approach from behind/ahead naturally; with the player stopped, spawning uses
  normal world speeds.
- No Gymnasium wrapper, sensors, reward, or training code yet (Parts 3-5).
