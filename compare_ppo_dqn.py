import csv
import os
import time
import matplotlib.pyplot as plt
import numpy as np
from stable_baselines3 import PPO, DQN

from highway_env import HighwayRLEnv
import symmetric_policy       # noqa: F401  (required for loading)
import symmetric_dqn_policy   # noqa: F401

N_EPISODES = 30
MAX_STEPS = 3000          # max steps per episode (so evaluation doesn't take too long)
SEED0 = 1000              # same seeds for both models

MODELS = [
    ("PPO (v10)", PPO, os.path.join("models", "best_model_v10", "best_model.zip")),
    ("DQN (sym v3)", DQN, os.path.join("models", "best_model_dqn_sym_v3", "best_model.zip")),
]


def evaluate(name, algo, path):
    model = algo.load(path)
    env = HighwayRLEnv(render_mode=None, max_steps=MAX_STEPS, show_sensors=False)
    rows = []
    for ep in range(N_EPISODES):
        obs, _ = env.reset(seed=SEED0 + ep)
        speed_sum, left, right, steps = 0.0, 0, 0, 0
        crashed = False
        while True:
            action, _ = model.predict(obs, deterministic=True)
            action = int(action)
            left += action == 1
            right += action == 2
            obs, reward, terminated, truncated, info = env.step(action)
            steps += 1
            speed_sum += env.speed
            if terminated:
                crashed = True
                break
            if truncated:
                break
        rows.append((steps, crashed, speed_sum / steps, left, right))
    env.close()

    steps = np.array([r[0] for r in rows], dtype=float)
    crashes = np.array([r[1] for r in rows], dtype=float)
    speed = np.array([r[2] for r in rows], dtype=float)
    left = np.array([r[3] for r in rows], dtype=float)
    right = np.array([r[4] for r in rows], dtype=float)
    return {
        "model": name,
        "mean_steps": steps.mean(),
        "median_steps": float(np.median(steps)),
        "crash_rate_pct": crashes.mean() * 100,
        "survived_full_pct": (1 - crashes.mean()) * 100,
        "avg_speed": speed.mean(),
        "left_actions": left.mean(),
        "right_actions": right.mean(),
    }


def plot_comparison(results, out_png):
    """Draws the PPO vs DQN comparison in a single image (4 charts)."""
    names = [r["model"] for r in results]
    colors = ["#1f77b4", "#ff7f0e", "#2ca02c", "#9467bd"][: len(names)]
    x = np.arange(len(names))

    fig, axes = plt.subplots(2, 2, figsize=(11, 8))
    fig.suptitle(
        f"NeuroDrive - PPO vs DQN ({N_EPISODES} episodes, max {MAX_STEPS} steps)",
        fontsize=14,
        fontweight="bold",
    )

    # 1) Mean and median steps
    ax = axes[0, 0]
    w = 0.38
    means = [r["mean_steps"] for r in results]
    medians = [r["median_steps"] for r in results]
    b1 = ax.bar(x - w / 2, means, w, label="Mean", color=colors)
    b2 = ax.bar(x + w / 2, medians, w, label="Median", color=colors, alpha=0.55, hatch="//")
    ax.bar_label(b1, fmt="%.0f", padding=2)
    ax.bar_label(b2, fmt="%.0f", padding=2)
    ax.set_xticks(x, names)
    ax.set_ylabel("Steps survived")
    ax.set_title("Survival length (higher is better)")
    ax.set_ylim(0, MAX_STEPS * 1.25)
    ax.legend(loc="upper right", ncol=2)
    ax.grid(True, axis="y", linestyle="--", alpha=0.4)

    # 2) Crash rate vs. completed episodes
    ax = axes[0, 1]
    crash = [r["crash_rate_pct"] for r in results]
    full = [r["survived_full_pct"] for r in results]
    b1 = ax.bar(x - w / 2, crash, w, label="Crashed %", color="#d62728")
    b2 = ax.bar(x + w / 2, full, w, label="Completed %", color="#2ca02c")
    ax.bar_label(b1, fmt="%.1f", padding=2)
    ax.bar_label(b2, fmt="%.1f", padding=2)
    ax.set_xticks(x, names)
    ax.set_ylabel("% of episodes")
    ax.set_ylim(0, 112)
    ax.set_title("Crash rate vs completed episodes")
    ax.legend()
    ax.grid(True, axis="y", linestyle="--", alpha=0.4)

    # 3) Average speed
    ax = axes[1, 0]
    speeds = [r["avg_speed"] for r in results]
    bars = ax.bar(x, speeds, 0.5, color=colors)
    ax.bar_label(bars, fmt="%.2f", padding=2)
    ax.set_xticks(x, names)
    ax.set_ylabel("Average speed")
    ax.set_ylim(0, 8)
    ax.set_title("Average speed (max = 6.5)")
    ax.grid(True, axis="y", linestyle="--", alpha=0.4)

    # 4) Left/right balance
    ax = axes[1, 1]
    lefts = [r["left_actions"] for r in results]
    rights = [r["right_actions"] for r in results]
    b1 = ax.bar(x - w / 2, lefts, w, label="Left", color="#17becf")
    b2 = ax.bar(x + w / 2, rights, w, label="Right", color="#bcbd22")
    ax.bar_label(b1, fmt="%.0f", padding=2)
    ax.bar_label(b2, fmt="%.0f", padding=2)
    ax.set_xticks(x, names)
    ax.set_ylabel("Avg steering actions / episode")
    ax.set_title("Left vs Right balance")
    ax.set_ylim(0, max(lefts + rights) * 1.3)
    ax.legend(loc="upper right")
    ax.grid(True, axis="y", linestyle="--", alpha=0.4)

    plt.tight_layout(rect=[0, 0, 1, 0.95])
    plt.savefig(out_png, dpi=150)
    plt.close(fig)
    print(f"Saved comparison chart to: {out_png}")


def main():
    results = []
    for name, algo, path in MODELS:
        if not os.path.exists(path):
            print(f"[skip] {name}: لم يتم العثور على {path}")
            continue
        print(f"Evaluating {name} on {N_EPISODES} episodes (max {MAX_STEPS} steps)...")
        results.append(evaluate(name, algo, path))

    if not results:
        return

    print()
    header = f"{'Model':<14}{'Mean steps':>12}{'Median':>9}{'Crash %':>9}{'Full %':>8}{'Avg speed':>11}{'Left':>8}{'Right':>8}"
    print(header)
    print("-" * len(header))
    for r in results:
        print(
            f"{r['model']:<14}{r['mean_steps']:>12.1f}{r['median_steps']:>9.0f}"
            f"{r['crash_rate_pct']:>9.1f}{r['survived_full_pct']:>8.1f}"
            f"{r['avg_speed']:>11.2f}{r['left_actions']:>8.1f}{r['right_actions']:>8.1f}"
        )

    os.makedirs("logs", exist_ok=True)

    # Save the chart first (so it's saved even if the CSV is open in Excel)
    try:
        plot_comparison(results, os.path.join("logs", "compare_ppo_vs_dqn.png"))
    except PermissionError:
        alt_png = os.path.join("logs", f"compare_ppo_vs_dqn_{int(time.time())}.png")
        plot_comparison(results, alt_png)

    out = os.path.join("logs", "compare_ppo_vs_dqn.csv")
    try:
        f = open(out, "w", newline="", encoding="utf-8")
    except PermissionError:
        # The file is probably open in Excel: save under an alternate name instead of crashing
        out = os.path.join("logs", f"compare_ppo_vs_dqn_{int(time.time())}.csv")
        print(f"[تنبيه] الملف الأصلي مفتوح في برنامج تاني، هتم الحفظ في: {out}")
        f = open(out, "w", newline="", encoding="utf-8")
    with f:
        w = csv.DictWriter(f, fieldnames=list(results[0].keys()))
        w.writeheader()
        w.writerows(results)
    print(f"\nSaved comparison to: {out}")


if __name__ == "__main__":
    main()