# Known Limitations

## 1. Hard obstacle density below original (safety-preserving tradeoff)
- **Context**: After predictive no-popping fix, 1px floor-invariance margin, and 3600-step horizon, hard-level obstacle spawn acceptance is lower than original `3bc687a`.
- **Current (tuned, 20000 steps, seed 0, count from step 30 after reset)**:
  - Accel: medium avg_cars=1.542 avg_obs=0.858 (n=16820), hard avg_cars=1.574 avg_obs=0.782 (n=16880)
  - Autopilot: medium avg_cars=2.030 avg_obs=0.710 (n=17456), hard avg_cars=2.376 avg_obs=0.516 (n=17900)
- **Original 3bc687a (autopilot, same method)**: medium avg_cars=1.486 avg_obs=0.837 (n=17600), hard avg_cars=1.437 avg_obs=1.054 (n=18170)
- **Cause**: Conservative 1px floor-shift margin and long predictive horizon are necessary for no-popping/blocking safety; they increase spawn rejections. Tuning (attempts/retry/intervals) partially recovered density but hard autopilot obstacles remain below target (0.8-1.2).
- **Safety**: No safety rules weakened; no-popping and no-blocked-band tests must pass.

## 2. Speed cost from predictive horizon 3600
- Predictive spawn checks use a 3600-step vectorized horizon to catch stop-go/slow-player long-horizon convergence (Task A root cause). This increases spawn-check CPU cost substantially compared to 600-step horizon and pre-fix baseline.
- DrivingEnv.step on hard with autopilot is below the 1500 steps/s target in this environment; see REPORT_SIMULATOR.md for measured numbers and cProfile.

## 3. test_no_popping --full runtime
- With horizon 3600, `test_no_popping.py --full` is significantly slower than the pre-fix 282s run. It should be run in background with a log.
