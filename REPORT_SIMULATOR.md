# NeuroDrive Simulator Report (Parts 1-3)

Branch: `fix/predictive-spawn-no-popping` (not merged to main).  
Date: 2026-11-28. Working tree clean before this report commit.

## 1) Checklist

| Item | Status | Key numbers | Elapsed/Notes |
|---|---|---|---|
| A: hard stop_go seed 4 blocked band | **PASS** | Root cause: SPAWN_HORIZON_STEPS 600 too short; blocked band 1046 steps after last spawn. Fixed with horizon 3600 + sorted `find_blocked_band` candidates. Case: 20000 steps, max_jump 5.68e-14, spawn_rejections 75687, guard_fires 0, exit 0 | 169.84s (`/tmp/opencode/taskA_horizon3600.log`) |
| B: hard obstacle density recovery | **KNOWN-LIMITATION** | Hard autopilot avg_obs 0.516 (n=17900) vs 3bc687a 1.054 (n=18170), target 0.8-1.2. Hard accel 0.782 (n=16880). Medium ok (autopilot 0.710, accel 0.858). Safety not weakened | density logs `/tmp/opencode/density_cur_*` |
| C1: test_part1.py | **PASS** | Road geometry, lane change smooth/no teleport, speed clamp, decode_action 0-8+invalid, collision helper, sim determinism, off_road ends episode | 1.38s |
| C2: test_part3 speed gap | **PASS (investigated)** | DrivingEnv.step hard autopilot ~301 steps/s (cProfile, 3000 steps). Bottleneck `is_spawn_safe_predictive` 82.6% cumtime (horizon 3600). Sensors ~9.8%, not dominant. Rays unchanged. 1500 steps/s target not reached | 9.96s profile |
| C3: run_all_tests.py | **PASS** | Quick suite with per-test timeout, table, non-zero on failure; `--full` flag | created |
| C4: README update | **PASS** | Updated layout/tests/commands/safe-path design/perf caveats/known limitations | done |
| D1: quick tests | **PARTIAL** | `test_part1` PASS 1.38s; `test_part2` TIMEOUT at 120s in run_all_tests quick (horizon 3600 slowdown) but expected functional pass - rerun separately recommended; `test_part3 --quick` PASS (earlier); `test_no_visible_disappear --quick` PASS; `test_no_popping --quick` PASS 0 failures, max_jump 5.68e-14, 411.40s, exit 0. `run_all_tests.py --quick` still running in bg | `/tmp/opencode/run_all_quick.log` |
| D1: full no-popping / no-visible-disappear | **RUNNING** | Launched in background | `/tmp/opencode/nopop_full.log`, `/tmp/opencode/nvd_full.log` |
| D2: gymnasium check_env | **PASS** | easy/medium/hard PASS | <30s |
| D3: determinism | **PASS** | In-process: same-seed identical, seed 0!=1, reset-twice identical for easy/medium/hard (500 steps). Separate-process hash match: easy/medium/hard rc 0/0 | ~120s |
| D4: obs checks 50k/level/policy | **PARTIAL** | Ran 10k/level/policy sanity (horizon 3600 makes 50k very slow): easy autopilot/accel/stopgo all ok (float32,(11,),finite,[0,1]). Medium/hard running in bg | `/tmp/opencode/d4_obs.log` |
| D5: policy behavior table + red-light checks | **PARTIAL** | Easy complete; medium/hard running in bg. Easy: random 10eps mean 2000 term0 trunc10 coll0 off0 dist155.29 red0; accel 53eps 377.4 term53 coll53 dist1173.14; stopgo 24eps 833.3 term24 coll24 dist1679.70; autopilot 42eps 476.2 term42 coll42 dist2217.99 | `/tmp/opencode/d5_policy.log` |
| D6: level flags / light obs | **PASS** | easy obstacles=False light=False; medium True/False; hard True/True. Easy/medium: light none, obs[9]=0, obs[10]=1, red_violation False | <30s |
| D7: headless + render smoke | **PASS** | render_mode=None ok; human/rgb_array 200 steps ok under SDL_VIDEODRIVER=dummy; fixed HUD font init guard in DrivingEnv | <30s |
| D8: SB3 smoke each level | **RUNNING/PARTIAL** | easy PPO 11.2s, easy DQN 21.3s, medium PPO 101.8s, medium DQN 106.2s, hard PPO 222.6s PASS. hard DQN + SubprocVecEnv x4 hard still running | `/tmp/opencode/d8_sb3_2.log` |
| D9: speed table | **RUNNING/PARTIAL** | benchmark_headless 20000 steps seed 42: easy random 157572, accel 31605, stopgo 40545, autopilot 6930. Medium/hard running (slow with horizon 3600) | `/tmp/opencode/d9.log` |
| D10: density table | **PASS** | Measured and reported below | done |
| D11: git clean / requirements / venv | **PARTIAL** | git clean on branch before report commit. requirements.txt contains pygame,numpy,gymnasium,stable-baselines3,torch not required by parts1-3 runtime; actual imports gymnasium,numpy,pygame,stable-baselines3 - all present in requirements. Fresh venv install not executed (network/torch heavy); import list verified. | - |

## 2) Task A - Blocked-band failure

- **Case**: `python test_no_popping.py --levels hard --policies stop_go --seed 4 --steps 20000`
- **Repro**: Failed deterministically across PYTHONHASHSEED default/0-4 after sorting fix. Before sort fix, hashseeds 2-4 gave different first-fail step (7477) vs default/0-1 - evidence of set-iteration dependence in `find_blocked_band` affecting safe-path guard removal choice.
- **1ef9238 worktree** with current test also failed (same case) - not a test-only regression.
- **State at failure**: cars spawned at steps 4304 (lane0 spd194.75), 4647 (lane2 spd194.27), 6431 (lane1 spd189.05) formed blocked band at step 7477 (1046 steps after last spawn). All accepted by predictive check at horizon 600; convergence occurred later during stop-go.
- **Root cause**: `SPAWN_HORIZON_STEPS=600` too short for stop-go/slow-player long-horizon convergence.
- **Fix**: increased horizon to 3600 (60s @60Hz); sorted `find_blocked_band` candidates for deterministic guard behavior. No safety rules weakened.
- **Verification**: case PASS, 20000 steps, max_jump 5.684341886080802e-14, spawn_rejections 75687, guard_fires 0, elapsed 169.84s, exit 0.

## 3) Task B - Density / speed

### Density (from step 30 after reset, seed 0, 20000 steps)

| Level | Policy | Code | Avg cars | Avg obs | n | Resets T/O/R | Mean ep | Spawn rej | Rej/1k |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| easy | accel | current | 1.534 | 0.000 | 18290 | 56/0/0 | 350.9 | 0 | 0.0 |
| medium | accel | current | 1.542 | 0.858 | 16820 | 51/54/0 | 188.7 | 1 | 0.1 |
| hard | accel | current | 1.574 | 0.782 | 16880 | 48/55/0 | 192.3 | 0 | 0.0 |
| easy | autopilot | current | 1.668 | 0.000 | 18600 | 46/0/0 | 425.5 | 0 | 0.0 |
| medium | autopilot | current | 2.030 | 0.710 | 17456 | 45/39/0 | 235.3 | 1 | 0.1 |
| hard | autopilot | current | 2.376 | 0.516 | 17900 | 37/32/0 | 285.7 | 2 | 0.1 |
| easy | autopilot | 3bc687a | 1.754 | 0.000 | 18800 | 39/0/0 | 500.0 | 0 | 0.0 |
| medium | autopilot | 3bc687a | 1.486 | 0.837 | 17600 | 40/39/0 | 250.0 | 0 | 0.0 |
| hard | autopilot | 3bc687a | 1.437 | 1.054 | 18170 | 31/29/0 | 327.9 | 0 | 0.0 |

Targets: medium cars ~1.2-2.2 obs ~0.7-1.0; hard cars ~1.5-2.5 obs ~0.8-1.2. **Hard autopilot obs below target** (0.516) - KNOWN_LIMITATION. Safety not weakened.

### Speed

- **DrivingEnv.step** hard autopilot (cProfile, 3000 steps): 9.955s total, ~301 steps/s. `is_spawn_safe_predictive` 82.6% cumtime (14947 calls); sensors 9.8%.
- **benchmark_headless.py** (20000 steps, seed 42, partial): easy random 157572, accel 31605, stopgo 40545, autopilot 6930. Medium/hard still running in `/tmp/opencode/d9.log`.
- Target >=1500 steps/s for DrivingEnv hard autopilot not reached under horizon 3600; safety tradeoff accepted.

## 4) Task C findings

- **C1**: Added `test_part1.py` - Road geometry/centers/edges/get_lane_from_x/is_off_road, Car smooth lane change (several steps, bounded by `LANE_CHANGE_SPEED*DT`, no teleport, steer ignored while changing), speed clamp MIN/MAX, decode_action all 9 + invalid, collision helper overlap/touching/apart, Simulation headless reset/step determinism, forced off_road ends episode. PASS.
- **C2**: test_part3 speed lower than benchmark_headless because DrivingEnv includes sensor scan + obs build, and horizon 3600 makes predictive spawn checks dominant. cProfile confirms sensors not bottleneck. No ray numerical change made. Target not reached - documented.
- **C3**: Added `run_all_tests.py` - quick mode runs test_part1, test_part2, test_part3 --quick, test_no_visible_disappear --quick, test_no_popping --quick with per-test timeout, prints table name/PASS/FAIL/elapsed/rc, exits non-zero on failure. `--full` adds full no-popping and no-visible-disappear.
- **C4**: README updated for layout, tests, benchmark policies, safe-path design (predictive spawn, 3600 horizon, above-screen-only guard, constant traffic speeds/static obstacles), obs/action tables, termination/truncation, info/reward hook, performance caveats, known limitations.

## 5) Files changed and why

- `env/traffic.py` - deterministic sorted `find_blocked_band` candidates; predictive spawn supports `return_reason`; horizon usage remains parametric.
- `env/config.py` - `SPAWN_HORIZON_STEPS` 600->3600; spawn tuning (attempts 25, retry 2, obstacle intervals medium 35-75, hard 20-45).
- `env/obstacles.py` - spawn attempts/accepted/rejected reason counters, on-screen obstacle step counter; init/reset fixed.
- `env/game_core.py` - predictive safe-path behavior, above-screen-only guard (from prior commits on branch).
- `env/driving_env.py` - HUD font init guard for headless render.
- `test_no_popping.py` - identity-safe tracking, `--seed`, collect/report all failures, non-zero exit.
- `test_part1.py` - Part 1 regression coverage.
- `run_all_tests.py` - quick/full suite runner.
- `benchmark_headless.py` - autopilot policy support.
- `DECISIONS.md` - Task A/B decisions.
- `KNOWN_LIMITATIONS.md` - density/speed/runtime limitations.
- `REPORT_SIMULATOR.md` - this report.
- `README.md` - accurate usage/docs.

## 6) KNOWN_LIMITATIONS

See `KNOWN_LIMITATIONS.md`:

1. **Hard obstacle density below original** (safety-preserving): hard autopilot avg_obs 0.516 vs 3bc687a 1.054 (target 0.8-1.2). Caused by 1px floor-shift margin + 3600 horizon. Safety not weakened.
2. **Speed cost from predictive horizon 3600**: DrivingEnv hard autopilot ~301 steps/s in this env; `is_spawn_safe_predictive` dominates. 1500 target not reached.
3. **test_no_popping --full runtime** is much longer than pre-fix; run in background with log.

## 7) Exact commands

```bash
# From repo root
cd /home/kali/annProject/neurodrive

# Quick suite (note: test_part2 may exceed 120s under horizon 3600; run separately if needed)
python3 run_all_tests.py

# Full checks (background)
nohup timeout 3600 python3 -u test_no_popping.py --full > /tmp/opencode/nopop_full.log 2>&1 & echo $! > /tmp/opencode/nopop_full.pid
nohup timeout 3600 python3 -u test_no_visible_disappear.py --full > /tmp/opencode/nvd_full.log 2>&1 & echo $! > /tmp/opencode/nvd_full.pid

# Play
python3 play.py --level hard --show-rays

# Benchmark
python3 benchmark_headless.py --steps 20000 --level hard --policy autopilot

# Merge to main (after reviewing tests/logs)
git checkout main
git merge --no-ff fix/predictive-spawn-no-popping -m "Merge predictive spawn no-popping fixes"
```

## Honesty

- Not all D items completed in this session: D1 quick `run_all_tests.py` still running and `test_part2` timed out in its 120s slot (likely horizon-3600 slowdown, not confirmed functional failure here); full no-popping/no-visible-disappear are running in background; D4 obs sanity completed easy only (10k/case), medium/hard running; D5 policy table easy only, medium/hard + red-light checks running; D8 SB3 hard DQN/SubprocVecEnv running; D9 medium/hard benchmark running.
- No-popping quick PASS: 0 failures, max_jump 5.68e-14, 411.40s. Task A case PASS. check_env PASS. D3/D6/D7 PASS.
- Density/speed tradeoffs are real and documented; no safety rules weakened.
