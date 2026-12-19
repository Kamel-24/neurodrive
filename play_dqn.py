import os
from stable_baselines3 import DQN

from highway_env import HighwayRLEnv
from stage1_highway import LANE_WIDTH, ROAD_LEFT
import symmetric_dqn_policy  # noqa: F401  (the import is required so the symmetric model can be loaded)


def resolve_model_path():
    candidates = [
        os.path.join("models", "best_model_dqn_sym_v3", "best_model.zip"),
        os.path.join("models", "dqn_neurodrive_dqn_sym_v3.zip"),
        os.path.join("models", "best_model_dqn_v1", "best_model.zip"),
        os.path.join("models", "dqn_neurodrive_dqn_v1.zip"),
    ]
    for path in candidates:
        if os.path.exists(path):
            return path
    raise FileNotFoundError(
        "لم يتم العثور على نموذج DQN. شغّل train_dqn.py أولاً."
    )


def main():
    model_path = resolve_model_path()
    print(f"Loading trained DQN model from: {model_path}")

    model = DQN.load(model_path)
    env = HighwayRLEnv(render_mode="human", max_steps=10_000_000, show_sensors=True)

    obs, _ = env.reset(seed=100)
    episode_num = 1
    episode_reward = 0.0
    left_count = 0
    right_count = 0
    lane_steps = [0, 0, 0]
    speed_sum = 0.0
    n_steps = 0

    while True:
        action, _ = model.predict(obs, deterministic=True)
        action = int(action)
        if action == 1:
            left_count += 1
        elif action == 2:
            right_count += 1

        obs, reward, terminated, truncated, info = env.step(action)
        episode_reward += reward
        if not env.crashed and env.player_rect is not None:
            lane = min(2, max(0, int((env.player_rect.centerx - ROAD_LEFT) // LANE_WIDTH)))
            lane_steps[lane] += 1
            speed_sum += env.speed
            n_steps += 1

        if env.screen is None:
            break

        if truncated or info.get("should_reset", False):
            print(
                f"Episode {episode_num} finished | "
                f"Steps: {info.get('steps', 0)} | "
                f"Score: {info.get('score', 0.0):.1f} | "
                f"Total Reward: {episode_reward:.2f} | "
                f"Crashed: {info.get('crashed', False)} | "
                f"Left: {left_count} | Right: {right_count} | "
                f"Lanes L/M/R steps: {lane_steps} | Avg speed: {speed_sum / max(1, n_steps):.2f}"
            )
            episode_num += 1
            episode_reward = 0.0
            left_count = 0
            right_count = 0
            lane_steps = [0, 0, 0]
            speed_sum = 0.0
            n_steps = 0
            obs, _ = env.reset()

    env.close()


if __name__ == "__main__":
    main()