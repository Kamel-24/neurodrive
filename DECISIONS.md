# Decisions

## 2026-11-28 - Task A: horizon and determinism
- **find_blocked_band determinism**: Iterated `candidates` set in sorted order. Set iteration over floats is value-deterministic but the "first blocked band" selection affected `_enforce_safe_path` removal choice, causing PYTHONHASHSEED-sensitive sim divergence. Sorted order gives deterministic, reproducible behavior.
- **SPAWN_HORIZON_STEPS 600 -> 3600**: Root cause for hard stop_go seed 4 blocked band was long-horizon convergence (1046 steps) beyond 600-step horizon during stop-go/slow player. Increased to 3600 (60s @60Hz). Grid cost grows linearly with horizon; accepted as a safety-first tradeoff. Analytic unbounded interval math would be faster but is a larger refactor; kept as a known optimization opportunity.
- **Safety rules not weakened**: 1px floor-invariance margin kept; predictive checks unchanged except longer horizon.

## 2026-11-28 - Task B: density tuning
- Kept 1px floor-invariance margin and 3600-step horizon (safety). Did not implement exact floor-shift enumeration because the 1px margin is the tight worst-case for unknown player-speed fractional shift; replacing with two-shift check would be equivalent in safety but requires careful proof and did not show clear gain in this time-box. Chose tuning instead.
- Tuned config: SPAWN_MAX_ATTEMPTS 20->25, SPAWN_RETRY_STEPS 3->2, obstacle intervals medium (40,85)->(35,75), hard (25,55)->(20,45).
- Result: hard autopilot obstacles improved but remain below 3bc687a (0.516 vs 1.054). Recorded in KNOWN_LIMITATIONS.md.
