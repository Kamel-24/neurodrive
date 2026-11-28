"""Run NeuroDrive test suite with per-test timeouts and a summary table."""

from __future__ import annotations

import argparse
import os
import subprocess
import sys
import time
from dataclasses import dataclass

os.environ.setdefault("SDL_VIDEODRIVER", "dummy")
os.environ.setdefault("SDL_AUDIODRIVER", "dummy")


@dataclass
class TestSpec:
    name: str
    cmd: list[str]
    timeout: int


def specs(quick: bool, full: bool) -> list[TestSpec]:
    py = sys.executable
    base = [
        TestSpec("test_part1", [py, "test_part1.py"], 120),
        TestSpec("test_part2", [py, "test_part2.py"], 120),
        TestSpec("test_part3_quick", [py, "test_part3.py", "--quick"], 300),
        TestSpec("test_no_visible_disappear_quick", [py, "test_no_visible_disappear.py", "--quick"], 120),
        TestSpec("test_no_popping_quick", [py, "test_no_popping.py", "--quick"], 600),
    ]
    if full:
        base += [
            TestSpec("test_no_visible_disappear_full", [py, "test_no_visible_disappear.py", "--full"], 3600),
            TestSpec("test_no_popping_full", [py, "test_no_popping.py", "--full"], 3600),
        ]
    return base


def run_one(spec: TestSpec, log_dir: str) -> tuple[str, int, float, str]:
    log_path = os.path.join(log_dir, f"{spec.name}.log")
    t0 = time.perf_counter()
    with open(log_path, "w", encoding="utf-8") as log:
        log.write(f"$ {' '.join(spec.cmd)}\n\n")
        log.flush()
        try:
            p = subprocess.run(
                spec.cmd,
                stdout=log,
                stderr=subprocess.STDOUT,
                timeout=spec.timeout,
                env={**os.environ, "SDL_VIDEODRIVER": "dummy", "SDL_AUDIODRIVER": "dummy"},
                cwd=os.path.dirname(os.path.abspath(__file__)),
            )
            rc = p.returncode
        except subprocess.TimeoutExpired:
            rc = 124
            log.write("\n[TIMEOUT]\n")
    elapsed = time.perf_counter() - t0
    status = "PASS" if rc == 0 else ("TIMEOUT" if rc == 124 else "FAIL")
    return status, rc, elapsed, log_path


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--full", action="store_true", help="Include --full tests (long running)")
    ap.add_argument("--quick", action="store_true", help="Quick mode (default)")
    ap.add_argument("--log-dir", default="/tmp/opencode/run_all_tests_logs")
    args = ap.parse_args()
    os.makedirs(args.log_dir, exist_ok=True)
    tests = specs(quick=True, full=args.full)
    results = []
    for spec in tests:
        print(f"RUN {spec.name} ...", flush=True)
        status, rc, elapsed, log_path = run_one(spec, args.log_dir)
        results.append((spec.name, status, rc, elapsed, log_path))
        print(f"  {status} rc={rc} elapsed={elapsed:.2f}s log={log_path}", flush=True)

    print("\nSummary")
    print(f"{'test':40s} {'status':8s} {'rc':>4s} {'elapsed_s':>10s}")
    for name, status, rc, elapsed, _ in results:
        print(f"{name:40s} {status:8s} {rc:4d} {elapsed:10.2f}")
    failed = [r for r in results if r[1] != "PASS"]
    if failed:
        print(f"\nFAILED {len(failed)}/{len(results)}")
        return 1
    print(f"\nALL PASS {len(results)}/{len(results)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
