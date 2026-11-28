# NeuroDrive

A 2D top-down highway driving simulator designed as a Gymnasium +
Stable-Baselines3 reinforcement-learning environment.

**Part 1 (Game Engine and Physics)**, **Part 2 (Traffic, Obstacles, and
Traffic Light)**, and **Part 3 (Sensors and Gymnasium Environment)** are
implemented. Parts 4-5 (reward tuning, PPO/DQN training, evaluation) are not
implemented yet.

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
│   ├── traffic_light.py   # Part 2: traffic light state machine
│   ├── sensors.py         # Part 3: 7-ray sensor
│   └── driving_env.py     # Part 3: Gymnasium DrivingEnv
├── train/                 # Part 4/5 placeholder package
├── eval/                  # Part 5 placeholder package
├── models/  logs/  results/
├── play.py                # manual keyboard driving (--show-rays)
├── benchmark_headless.py  # headless steps/sec benchmark
├── test_part2.py
├── test_part3.py
├── requirements.txt
└── README.md
```

## Installation

### Requirements

- **Python**: 3.10+ (tested with Python 3.13)
- **OS**: Linux/macOS/Windows (manual play needs a display; headless training/benchmarks do not)
- **Python packages** (from `requirements.txt`):

```text
pygame>=2.5.0
numpy>=1.24.0
gymnasium>=0.29.0
stable-baselines3>=2.2.0
matplotlib>=3.7.0
pandas>=2.0.0
tensorboard>=2.14.0
```

Parts 1-3 only need `pygame`, `numpy`, and `gymnasium`. The remaining packages are for planned Parts 4-5 (training/evaluation).

### Install from GitHub

```bash
git clone https://github.com/Kamel-24/neurodrive.git
cd neurodrive

# Create and activate a virtual environment (recommended)
python3 -m venv .venv
source .venv/bin/activate        # Linux/macOS
# .venv\Scripts\activate         # Windows

# Install dependencies
pip install --upgrade pip
pip install -r requirements.txt
```

### Verify installation

```bash
python3 test_part2.py
python3 test_part3.py
python3 play.py --level easy --seed 0
```

## Run

Manual driving:

```bash
python play.py --level easy
python play.py --level medium
python play.py --level hard
python play.py --level hard --seed 42
python play.py --level hard --show-rays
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
python test_part2.py
python test_part3.py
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

## Part 3: Sensors and Gymnasium Environment

### DrivingEnv usage

```python
from env.driving_env import DrivingEnv

env = DrivingEnv(level="hard", render_mode=None, seed=0)
obs, info = env.reset(seed=0)
obs, reward, terminated, truncated, info = env.step(5)  # Discrete(9)
env.close()
```

Constructor: `DrivingEnv(level="easy", render_mode=None, seed=0, reward_fn=None)`.
`render_mode` supports `None` (headless), `"human"` (pygame window), and
`"rgb_array"` (returns `(H, W, 3)` uint8 frame; cheap offscreen surface).

### Observation space

`Box(low=0.0, high=1.0, shape=(11,), dtype=np.float32)` — frozen layout:

| Index | Name | Range | Meaning |
|---:|---|---:|---|
| 0..6 | `ray_0..ray_6` | [0,1] | Normalized ray distance at angles -90,-60,-30,0,30,60,90 deg; 0 = touching, 1 = nothing within range |
| 7 | `speed` | [0,1] | `car.speed / MAX_SPEED` |
| 8 | `lane` | [0,1] | `car.normalized_lane` (0 leftmost lane center, 1 rightmost) |
| 9 | `light` | {0,0.5,1} | `traffic_light.light_value`: 0 green/none, 0.5 yellow, 1 red |
| 10 | `stop_dist` | [0,1] | `traffic_light.normalized_stop_distance(player_front_y)`; 1 if no light or passed |

### Action space

`Discrete(9)`, `action = steer * 3 + speed`:

| steer | meaning | speed | meaning |
|---:|---|---:|---|
| 0 | left | 0 | brake |
| 1 | stay | 1 | hold |
| 2 | right | 2 | accelerate |

### Ray convention and range

- Angles: 0° = straight ahead (up screen, negative y), negative = left, positive = right, -90° left, +90° right.
- Direction: `dx = sin(a)`, `dy = -cos(a)`.
- Origin: player rect center (`car.x, car.y`).
- Range: `RAY_MAX_RANGE = 580` px (config). Rects are clipped to the visible screen (`y >= 0`) before ray tests so rays never see objects above the top of the screen, where the runtime safe-path guard may remove cars.
- Hits: nearest of traffic/obstacle rects (`Simulation.get_all_obstacle_rects()`) or road left/right edge lines. Normalized by `RAY_MAX_RANGE`, clipped to [0,1].

### Termination / truncation

- `terminated = True` on collision or off-road (`done = collision or off_road`), same as Simulation.
- `truncated = True` when `steps >= MAX_EPISODE_STEPS` (default 2000, config) and not terminated.
- If both would occur, `terminated` takes priority.
- After `terminated` or `truncated`, `step()` raises `RuntimeError` until `reset()` is called.

### Reset seeding

`reset(seed=None, options=None)` calls `super().reset(seed=seed)`. If `seed` is provided, the Simulation and episode RNG are reseeded with it. If `seed` is `None`, the env uses its own seeded episode RNG so consecutive episodes differ but are reproducible from the constructor seed.

### Reward hook

```python
RewardFn = Callable[[dict, dict, int, bool], float]
# reward_fn(prev_info, info, action, terminated) -> float
```

`DrivingEnv(..., reward_fn=None)`. If `None`, uses a TEMPORARY placeholder:
`+PLACEHOLDER_SPEED_REWARD_SCALE * speed/MAX_SPEED` per step, and
`PLACEHOLDER_COLLISION_PENALTY` on collision/off-road. Part 4 should pass a
reward function from `train/reward.py` without editing `driving_env.py`.

`info` passed to the hook includes contract keys and extras: `collision`,
`off_road`, `red_violation`, `stopped_properly`, `speed`, `distance`, `light`,
`lane`, `target_lane`, `done`, `steps`, `terminated`, `truncated`,
`road_free`.

### DrivingEnv info dict

Contract keys: `collision`, `red_violation`, `distance`, `speed`, `light`.
Extra keys: `off_road`, `lane`, `target_lane`, `done`, `stopped_properly`,
`steps`, `terminated`, `truncated`, `road_free`, `is_success`.

### Part 3 performance

Measured by `test_part3.py` on this machine (headless DrivingEnv.step, includes
sensors, 50k steps/level, random actions, resets on done):

| Level | Steps/sec |
|---|---:|
| Easy | ~15,305 |
| Medium | ~8,628 |
| Hard | ~8,597 |

## Benchmarks

Measured on this machine with `python benchmark_headless.py --steps 100000 --level ...`
(headless, includes physics, managers, light, collisions, resets):

| Level | Steps/sec | Resets | Safe-path removals |
|---|---:|---:|---:|
| Easy | ~123,000 | 0 | 0 |
| Medium | ~18,600 | 0 | 159 |
| Hard | ~18,100 | 0 | 133 |

## Part 1/2 compatibility / changes

Part 1/2 APIs were kept intact. Changes made:

- `env/config.py`: extended with Part 2 level configs and Part 3 sensor/env constants (`NUM_RAYS`, `RAY_ANGLES_DEG`, `RAY_MAX_RANGE`, `MAX_EPISODE_STEPS`, placeholder reward constants). No existing constant renamed or removed.
- `env/game_core.py`: added optional `level`, Part 2 managers, `set_level`, `get_all_obstacle_rects`, extra info keys; legacy Part 1 obstacle helpers preserved. No Part 3 behavior change to step/reset semantics.
- `play.py`: added Part 2 level/HUD and Part 3 `--show-rays` debug drawing.
- `benchmark_headless.py`: added `--level`.
- `env/__init__.py`: exports Part 2/3 classes.

## Known limitations / handoff notes

- The traffic-light stop line uses the player front bumper crossing the line.
  `distance_to_stop_line` is `player_front_y - stop_line_y` (positive when the
  line is ahead on screen, negative after passing).
- The runtime safe-path guard removes objects when relative traffic motion closes
  a band. This preserves the invariant but can occasionally remove a visible car
  off-screen; Part 3 sensors clip rects to `y >= 0` and cap ray range to avoid
  seeing above-screen objects.
- Traffic spawn is intentionally conservative when the player is moving so cars
  approach; with the player stopped, spawning uses normal world speeds.
- `DrivingEnv` reward is a TEMPORARY placeholder; Part 4 must replace it via the
  `reward_fn` hook.
- `rgb_array` rendering is supported via an offscreen pygame Surface (cheap), but
  it is not as optimized as a dedicated rendering backend.
- Gymnasium `check_env` passes; stable-baselines3 was not installed in this
  environment so the SB3 smoke test was skipped.
