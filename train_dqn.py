import csv
import os
import matplotlib.pyplot as plt
import numpy as np
from stable_baselines3 import DQN
from stable_baselines3.common.callbacks import BaseCallback, EvalCallback
from stable_baselines3.common.monitor import Monitor
from stable_baselines3.common.vec_env import DummyVecEnv

from highway_env import HighwayRLEnv
from symmetric_dqn_policy import SymmetricDQNPolicy

VERSION = "dqn_sym_v3"
N_ENVS = 4


class ProgressLoggerCallback(BaseCallback):
    """Logs the mean reward, mean steps, and the share of safe (crash-free) episodes to a CSV."""

    def __init__(self, csv_path, log_every_episodes=10, verbose=1):
        super().__init__(verbose)
        self.csv_path = csv_path
        self.log_every_episodes = log_every_episodes
        self.episode_rewards = []
        self.episode_lengths = []
        self.episode_safe = []
        self.episode_count = 0

        os.makedirs(os.path.dirname(self.csv_path), exist_ok=True)
        with open(self.csv_path, mode="w", newline="", encoding="utf-8") as f:
            writer = csv.writer(f)
            writer.writerow([
                "episode",
                "timesteps",
                "mean_reward_last_n",
                "mean_steps_last_n",
                "safe_rate_pct_last_n",
            ])

    def _on_step(self) -> bool:
        dones = self.locals.get("dones", [])
        infos = self.locals.get("infos", [])

        for idx, done in enumerate(dones):
            if not done:
                continue

            self.episode_count += 1
            info = infos[idx] if idx < len(infos) else {}
            ep_info = info.get("episode")

            if ep_info is not None:
                ep_rew = float(ep_info.get("r", 0.0))
                ep_len = int(ep_info.get("l", info.get("steps", 0)))
            else:
                ep_rew = 0.0
                ep_len = int(info.get("steps", 0))

            crashed = bool(info.get("crashed", False))
            is_safe = 1.0 if not crashed else 0.0

            self.episode_rewards.append(ep_rew)
            self.episode_lengths.append(ep_len)
            self.episode_safe.append(is_safe)

            if self.episode_count % self.log_every_episodes == 0:
                n = self.log_every_episodes
                mean_rew = float(np.mean(self.episode_rewards[-n:]))
                mean_len = float(np.mean(self.episode_lengths[-n:]))
                safe_rate = float(np.mean(self.episode_safe[-n:])) * 100.0

                with open(self.csv_path, mode="a", newline="", encoding="utf-8") as f:
                    writer = csv.writer(f)
                    writer.writerow([
                        self.episode_count,
                        int(self.num_timesteps),
                        round(mean_rew, 3),
                        round(mean_len, 1),
                        round(safe_rate, 1),
                    ])

                if self.verbose > 0:
                    print(
                        f"[Ep {self.episode_count:4d} | Steps {self.num_timesteps:7d}] "
                        f"Mean Reward: {mean_rew:6.2f} | "
                        f"Mean Steps: {mean_len:5.1f} | "
                        f"Safe/No-Crash Rate: {safe_rate:5.1f}%"
                    )

        return True


def plot_learning_curve(csv_path, out_png):
    """Plots the Symmetric DQN learning curve and saves it as an image."""
    if not os.path.exists(csv_path):
        return

    episodes, mean_rewards, mean_steps, safe_rates = [], [], [], []
    with open(csv_path, mode="r", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for row in reader:
            episodes.append(int(row["episode"]))
            mean_rewards.append(float(row["mean_reward_last_n"]))
            mean_steps.append(float(row["mean_steps_last_n"]))
            safe_rates.append(float(row["safe_rate_pct_last_n"]))

    if not episodes:
        return

    fig, axes = plt.subplots(3, 1, figsize=(9, 8), sharex=True)
    fig.suptitle(f"NeuroDrive - Symmetric DQN Training ({VERSION})", fontsize=14, fontweight="bold")

    axes[0].plot(episodes, mean_rewards, color="#ff7f0e", linewidth=2)
    axes[0].set_ylabel("Mean Reward")
    axes[0].grid(True, linestyle="--", alpha=0.5)

    axes[1].plot(episodes, mean_steps, color="#2ca02c", linewidth=2)
    axes[1].set_ylabel("Mean Steps")
    axes[1].grid(True, linestyle="--", alpha=0.5)

    axes[2].plot(episodes, safe_rates, color="#d62728", linewidth=2)
    axes[2].set_ylabel("Safe Rate (%)")
    axes[2].set_xlabel("Episodes")
    axes[2].set_ylim(-5, 105)
    axes[2].grid(True, linestyle="--", alpha=0.5)

    plt.tight_layout(rect=[0, 0, 1, 0.96])
    plt.savefig(out_png, dpi=150)
    plt.close(fig)
    print(f"Saved Symmetric DQN learning curve to: {out_png}")


def make_train_env():
    env = HighwayRLEnv(render_mode=None, max_steps=1000, show_sensors=False)
    env = Monitor(env)
    return env


def main():
    os.makedirs("models", exist_ok=True)
    os.makedirs("logs", exist_ok=True)

    train_env = DummyVecEnv([make_train_env for _ in range(N_ENVS)])
    eval_env = Monitor(HighwayRLEnv(render_mode=None, max_steps=1000, show_sensors=False))

    csv_path = os.path.join("logs", f"training_progress_{VERSION}.csv")
    chart_path = os.path.join("logs", f"learning_curve_{VERSION}.png")

    progress_callback = ProgressLoggerCallback(csv_path=csv_path, log_every_episodes=10, verbose=1)
    eval_callback = EvalCallback(
        eval_env,
        best_model_save_path=os.path.join("models", f"best_model_{VERSION}"),
        log_path=os.path.join("logs", f"eval_{VERSION}"),
        eval_freq=max(10_000 // N_ENVS, 1),
        n_eval_episodes=10,
        deterministic=True,
        render=False,
    )

    model = DQN(
        policy=SymmetricDQNPolicy,
        env=train_env,
        learning_rate=5e-4,
        buffer_size=200_000,
        learning_starts=10_000,
        batch_size=256,
        gamma=0.99,
        # Important fix: with 4 environments, train_freq=4 meant one update per 16 samples (very slow).
        # Now one update per step (= every 4 samples) -> ~62k updates instead of ~15k.
        train_freq=1,
        gradient_steps=1,
        target_update_interval=2000,
        exploration_fraction=0.3,      # longer exploration
        exploration_initial_eps=1.0,
        exploration_final_eps=0.02,    # less randomness late in training (fewer crashes while learning)
        max_grad_norm=10,
        policy_kwargs=dict(net_arch=[128, 128]),
        verbose=0,
        seed=42,
    )

    total_timesteps = 250_000
    print(f"Starting Symmetric DQN training ({VERSION}) for {total_timesteps:,} timesteps...")
    model.learn(
        total_timesteps=total_timesteps,
        callback=[progress_callback, eval_callback],
    )

    final_model_path = os.path.join("models", f"dqn_neurodrive_{VERSION}")
    model.save(final_model_path)
    print(f"Training completed! Final Symmetric DQN model saved to: {final_model_path}.zip")

    plot_learning_curve(csv_path, chart_path)

    train_env.close()
    eval_env.close()


if __name__ == "__main__":
    main()