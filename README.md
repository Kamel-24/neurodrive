# NeuroDrive

A 2D top-down highway driving simulator designed as a Gymnasium +
Stable-Baselines3 reinforcement-learning environment.

**Part 1 (Game Engine and Physics)**, **Part 2 (Traffic, Obstacles, and
Traffic Light)**, and **Part 3 (Sensors and Gymnasium Environment)** are
implemented. Parts 4-5 (reward tuning, PPO/DQN training, evaluation) are not
implemented yet.

## Project status and roadmap

### Current focus

The simulator (Parts 1 to 3) is implemented and verified. We are stabilizing and will start Part 4 (reward and PPO training) on the EASY level only. Part 4 and Part 5 are NOT implemented yet in this repository. Medium and Hard are playable and pass the safety tests run so far, but they are too slow for practical training and have the open items below.

### Status

| Area | Status | Notes |
|---|---|---|
| Part 1 (engine/physics) | Done and verified | `test_part1.py` PASS. |
| Part 2 (traffic/obstacles/light) | Done and verified | `test_part2.py` passes when run separately; see TODO for runtime. |
| Part 3 (sensors/Gymnasium env) | Done and verified | `check_env` PASS on easy/medium/hard; determinism checks PASS. |
| Part 4 (reward/training) | Not started | Planned on Easy first. Not part of this commit. |
| Part 5 (evaluation) | Not started | Planned after Part 4. Not part of this commit. |
| Easy level | Ready for training | `check_env`, determinism, and SB3 PPO/DQN smoke tests passed (PPO 11.2s, DQN 21.3s for 5000 steps). |
| Medium level | Works, slow, see TODO | Playable/safety-tested so far; too slow for practical training. |
| Hard level | Works, slow, fewer obstacles than original, see TODO | Playable/safety-tested so far; speed and density limitations below. |

### Next step: Part 4 on Easy only (planned, not in this commit)

- Add a reward function with all constants in one file (`train/reward.py`).
- Add a PPO training script with CSV logging and checkpoints.
- Add a quick evaluation table comparing the trained model against a random policy and an always-accelerate policy (to detect reward hacking such as standing still or zigzagging).
- Add a script to watch the model with sensor rays drawn.
- Only after Easy works, continue the curriculum to Medium and Hard with `--load`.

This plan is documented only; no Part 4/5 code is included in this commit.

### TODO before training on Medium and Hard

1. **Speed**: The predictive spawn check dominates (about 83% of `DrivingEnv.step` time on Hard, horizon `SPAWN_HORIZON_STEPS=3600`). Measured about 301 steps/s on Hard with the autopilot policy (cProfile, 3000 steps). SB3 smoke tests of 5,000 PPO steps took about 11.2 s (Easy), 101.8 s (Medium), 222.6 s (Hard). Planned fix: replace the numpy step-grid horizon check by exact analytic interval (event) math, because motion is linear with constant world speeds and the cost then does not grow with the horizon. Requirements: identical accept/reject decisions to the step-by-step reference (keep the reference as a test helper), same safety, target at least 1,500 steps/s on Hard with the autopilot.
2. **Hard obstacle density**: Autopilot average obstacles on screen 0.516 versus 1.054 in original commit `3bc687a` (target 0.8 to 1.2); average cars 2.376 versus 1.437 (seed 0, 20000 steps, count from step 30 after reset). Caused by the conservative 1px floor-shift margin plus the long horizon. Options: exact two-shift floor check proven at least as safe as the margin (with a test), or spawn parameter tuning without weakening safety.
3. **Test runtime**: `test_no_popping --full` is very long with horizon 3600. `test_part2.py` exceeded 120 s inside `run_all_tests.py` (timeout raised to 300 s in the runner). Speed work in (1) should fix this.
4. **Verification items not confirmed at the time of this commit** (from logs checked in this task; do not treat as PASS): full no-popping run (`/tmp/opencode/nopop_full.log` - in progress, no final exit 0); full no-visible-disappear run (`/tmp/opencode/nvd_full.log` - in progress, no final exit 0); SB3 smoke on Hard DQN and SubprocVecEnv (`/tmp/opencode/d8_sb3_2.log` - hard PPO shown, hard DQN/SubprocVecEnv not confirmed); observation checks at 50k steps per level (`/tmp/opencode/d4_obs.log` - easy/medium 10k sanity ok, hard/50k not confirmed); policy and red-light behaviour table on Medium and Hard (`/tmp/opencode/d5_policy.log` - easy only, no DONE); speed table for Medium and Hard (`/tmp/opencode/d9.log` - easy only, medium/hard not confirmed); `run_all_tests.py --quick` (`/tmp/opencode/run_all_quick.log` - timeouts/incomplete, no final summary); fresh virtual environment install from `requirements.txt` (not executed).
5. **Part 5 evaluation baseline note**: A uniformly random policy keeps the car almost stopped (about 4.45 px/s), so its results can look misleading (no collisions, tiny distance). The evaluation table must also include an always-accelerate or autopilot baseline and explain this.
6. **Curriculum training time** depends on (1); estimate training time again after the speed fix before starting Medium and Hard.

Details: [`KNOWN_LIMITATIONS.md`](KNOWN_LIMITATIONS.md), [`DECISIONS.md`](DECISIONS.md), [`REPORT_SIMULATOR.md`](REPORT_SIMULATOR.md).

## Project layout

```text
neurodrive/
├── env/
│   ├── __init__.py
│   ├── config.py          # shared constants + level definitions
│   ├── road.py            # Part 1: road geometry + scrolling
│   ├── car.py             # Part 1: player car + collision helper
│   ├── game_core.py       # Part 1/2: fixed-timestep Simulation
│   ├── traffic.py         # Part 2: traffic cars + predictive spawn/safe-path
│   ├── obstacles.py       # Part 2: static obstacles
│   ├── traffic_light.py   # Part 2: traffic light state machine
│   ├── sensors.py         # Part 3: 7-ray sensor
│   └── driving_env.py     # Part 3: Gymnasium DrivingEnv
├── train/                 # Part 4/5 placeholder package
├── eval/                  # Part 5 placeholder package
├── models/  logs/  results/
├── play.py                # manual keyboard driving (--show-rays)
├── benchmark_headless.py  # headless steps/sec benchmark
├── run_all_tests.py       # quick/full test runner with summary table
├── test_part1.py
├── test_part2.py
├── test_part3.py
├── test_no_visible_disappear.py
├── test_no_popping.py
├── requirements.txt
├── DECISIONS.md
├── KNOWN_LIMITATIONS.md
├── REPORT_SIMULATOR.md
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
python benchmark_headless.py --steps 20000 --level hard --policy autopilot
python benchmark_headless.py --steps 20000 --level hard --policy random
# policies: random, accel, stopgo, autopilot
```

Tests:

```bash
python test_part1.py
python test_part2.py
python test_part3.py --quick
python test_no_visible_disappear.py --quick
python test_no_popping.py --quick
python run_all_tests.py          # quick suite, per-test timeout, summary table
python run_all_tests.py --full   # includes full no-popping/no-visible-disappear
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
- Range: `RAY_MAX_RANGE = 580` px (config). Rects are clipped to the visible screen (`y >= 0`) before ray tests so rays never see objects above the top of the screen.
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

### Performance (current, horizon 3600)

Predictive spawn safety uses `SPAWN_HORIZON_STEPS=3600` (60s @60Hz) to catch
stop-go/slow-player long-horizon convergence. This is safety-first and increases
spawn-check CPU cost compared to earlier 600-step/pre-fix runs. Numbers below
are measured on this machine; re-run benchmarks for your hardware.

**DrivingEnv.step (includes sensors/obs build; cProfile, 3000 steps, hard, autopilot):**
~301 steps/s. Bottleneck: `is_spawn_safe_predictive` ~83% cumtime; ray sensors
~10% and not dominant. Ray results unchanged.

**benchmark_headless.py (Simulation, 20000 steps, seed 42, measured):**

| Level | random | accel | stopgo | autopilot |
|---|---:|---:|---:|---:|
| Easy | 157,572 | 31,605 | 40,545 | 6,930 |
| Medium | see `/tmp/opencode/d9.log` | running | running | running |
| Hard | see `/tmp/opencode/d9.log` | running | running | running |

*Note: benchmark run may still be in progress in this session; consult the log
for final medium/hard numbers.*

## Safe-path / no-popping design

- **Predictive spawn check**: candidates are accepted only if they remain safe
  over `SPAWN_HORIZON_STEPS=3600` in the player-speed=0 reference frame, with a
  1px conservative floor-invariance margin.
- **Constant traffic world speeds / static obstacles**: relative motion is
  represented by objects moving down at `player_speed - world_speed`.
- **Above-screen-only runtime guard**: `_enforce_safe_path` may remove only
  objects whose rect is fully above the visible screen (`rect.bottom <= 0`).
  It never moves or deletes on-screen objects.
- **Offscreen cleanup** only when an object's whole rect is outside the screen
  with margin.
- `find_blocked_band` candidates are sorted for deterministic behavior.

## Known limitations

See [`KNOWN_LIMITATIONS.md`](KNOWN_LIMITATIONS.md). Key points:

- **Hard autopilot obstacle density** is below original 3bc687a target (0.516 vs
  ~1.05 on-screen avg; target 0.8-1.2) after safety-necessary margin+horizon.
  Safety rules were not weakened.
- **Speed** is reduced by horizon 3600; DrivingEnv hard autopilot is below 1500
  steps/s target in this environment.
- **`test_no_popping.py --full`** is slower than pre-fix; run in background.

## Part 1/2 compatibility / changes

Part 1/2/3 public APIs kept intact. Notable changes on this branch:

- `env/config.py`: `SPAWN_HORIZON_STEPS=3600`; spawn tuning params; no renamed/removed existing constants.
- `env/traffic.py`: predictive spawn safety, optional rejection reason, deterministic sorted band candidates.
- `env/obstacles.py`: spawn reason counters and on-screen step tracking.
- `env/game_core.py`: predictive safe-path guard; above-screen-only removal.
- `env/driving_env.py`: HUD font init guard for headless rgb_array/human render.
- `play.py`: `--level`, `--seed`, `--show-rays`.
- `benchmark_headless.py`: `--level`, `--policy`.
- Tests: `test_part1.py`, hardened `test_no_popping.py`, `run_all_tests.py`.
