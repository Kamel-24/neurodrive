# NeuroDrive 🚗🤖

**2D Autonomous Highway Driving Using Deep Reinforcement Learning**  
*A controlled, symmetric benchmark comparing **PPO (v10)** and **DQN (sym v3)** built with Gymnasium, Pygame, PyTorch, and Stable-Baselines3.*

![Python](https://img.shields.io/badge/Python-3.8%2B-3776AB?logo=python&logoColor=white)
![Gymnasium](https://img.shields.io/badge/Gymnasium-RL%20Env-0F766E)
![PyTorch](https://img.shields.io/badge/PyTorch-Deep%20Learning-EE4C2C?logo=pytorch&logoColor=white)
![Stable-Baselines3](https://img.shields.io/badge/SB3-PPO%20%7C%20DQN-0F172A)
![License](https://img.shields.io/badge/License-MIT-green)

---

## 📌 Overview

**NeuroDrive** is a custom 2D autonomous driving simulator where an AI agent learns to navigate a 3-lane highway populated with moving vehicles and static road cones—relying solely on virtual distance sensors.

To ensure a fair and rigorous comparison between **on-policy** (**PPO**) and **off-policy** (**DQN**) reinforcement learning:
- Both agents train on the exact same custom Gymnasium environment (`HighwayRLEnv`).
- Both use **mathematically enforced Left ↔ Right symmetry** built directly into their neural networks.
- Both share the same network size (`MLP [128, 128]`), training budget (`250,000` timesteps across 4 parallel environments), and random seed (`42`).

---

## 📊 Benchmark Results (30 Episodes, Max 3,000 Steps)

Both best checkpoints were evaluated deterministically on **30 identical environment seeds (`1000–1029`)** via `compare_ppo_dqn.py`:

| Metric | PPO (v10) | DQN (sym v3) | Observation |
| :--- | :---: | :---: | :--- |
| **Mean Survival Steps** | `2211.6` | **`2393.9`** | +182.3 steps for DQN |
| **Median Survival Steps** | **`2940.5`** | `2892.0` | Very close upper-tail performance |
| **Crash Rate** | `50.0%` | `50.0%` | Exact tie (15 / 30 episodes) |
| **Completed Rate** | `50.0%` | `50.0%` | Exact tie (15 / 30 episodes) |
| **Average Speed** *(max 6.5)* | `6.50` | `6.50` | Both maximize allowed speed |
| **Left / Right Actions** | `287.7 / 287.1` | **`231.9 / 231.4`** | Near-perfect symmetry (~19% fewer turns in DQN) |

> **Statistical Note:** With $n = 30$ evaluation episodes and a $50\%$ crash rate, the $95\%$ confidence interval is approximately $\pm 18\%$. Therefore, the difference in mean steps falls within expected variance and should not be treated as statistically conclusive.

![PPO vs DQN Comparison](logs/compare_ppo_vs_dqn.png)

---

## 🗂️ Project Structure

```text
NeuroDrive/
├── stage1_highway.py           # Base 540x820 Pygame simulator & manual driving baseline
├── highway_env.py              # Custom Gymnasium HighwayRLEnv (physics, sensors, rewards)
├── symmetric_policy.py         # mirror_obs(), action swap map & SymmetricActorCriticPolicy (PPO)
├── symmetric_dqn_policy.py     # SymmetricQNetwork & SymmetricDQNPolicy (DQN)
├── train_rl.py                 # PPO (v10) training script (4 parallel envs, CSV & curve plot)
├── play_rl.py                  # Live HUD demo for the best trained PPO model
├── train_dqn.py                # DQN (sym v3) training script (4 parallel envs, CSV & curve plot)
├── play_dqn.py                 # Live HUD demo for the best trained DQN model
├── compare_ppo_dqn.py          # Paired 30-episode benchmark script (CSV + 4-panel chart)
├── models/                     # Saved checkpoints (created during training)
└── logs/                       # Training CSVs, learning curves & comparison charts
```

---

## 🚘 Environment Design (`highway_env.py`)

### Observation Space — `Box(12,)`
| Indices | Feature | Range | Description |
| :---: | :--- | :---: | :--- |
| `0 – 6` | **7 Front Raycasts** | `[0, 1]` | Symmetric angles $[-75^\circ, -50^\circ, -25^\circ, 0^\circ, +25^\circ, +50^\circ, +75^\circ]$, max range `300 px` |
| `7 – 8` | **Side Clearance (L/R)** | `[0, 1]` | Blind-spot distance to nearest adjacent vehicle or wall (`90 px` range) |
| `9` | **`x_offset`** | `[-1, 1]` | Signed horizontal offset from the road centerline |
| `10` | **`vx_norm`** | `[-1, 1]` | Normalized lateral velocity (max `5.2 px/step`) with float tracking |
| `11` | **`norm_speed`** | `[0, 1]` | Normalized forward speed between `MIN_SPEED = 4.0` and `MAX_SPEED = 6.5` |

### Action Space — `Discrete(5)`
- `0`: Coast (keep lane & speed)
- `1`: Steer Left
- `2`: Steer Right
- `3`: Accelerate (`+0.3`, capped at `6.5`)
- `4`: Slow Down (`-0.3`, floored at `4.0`)

### Reward Shaping Highlights
- **Progression:** $+0.07 + 0.03 \times \text{speed\_frac}$ per step.
- **Collision (Terminal):** $-25.0$ upon hitting a vehicle, cone, or road edge.
- **Safety Margins:** Front ray warning ($< 0.25$), side blind-spot penalty ($-0.12$ when clearance $< 0.20$), speed-danger coupling ahead, and wall margin penalty ($-0.25$ within `45 px`).
- **Lane Discipline:** Mild steering cost ($-0.004$) and small centering bonus ($+0.02$).

---

## ⚖️ Mathematical Symmetry (Zero Directional Bias)

Early un-symmetrized agents drifted toward one side of the road due to random initialization. Both final policies enforce exact Left $\leftrightarrow$ Right invariance by evaluating both the original observation $o$ and its mirrored version $\text{mirror}(o)$:

$$\text{Output}(o) = \frac{1}{2}\Big(\text{Raw}(o) + \text{swap}_{L \leftrightarrow R}\big(\text{Raw}(\text{mirror}(o))\big)\Big)$$

- **Action permutation:** `_SWAP = [0, 2, 1, 3, 4]` (swaps Left $\leftrightarrow$ Right only).
- **Verification:** Tested across **7,979 sampled states** with a maximum asymmetry discrepancy of **`0.0`**.

---

## ⚙️ Training Setup

| Hyperparameter | PPO (`v10`) | DQN (`dqn_sym_v3`) |
| :--- | :---: | :---: |
| **Algorithm Family** | On-Policy Actor-Critic | Off-Policy Value-Based |
| **Parallel Envs / Steps** | 4 / `250,000` | 4 / `250,000` |
| **Network Architecture** | MLP `[128, 128]` Symmetric | MLP `[128, 128]` Symmetric |
| **Learning Rate** | `3e-4` | `5e-4` |
| **Batch Size** | `256` (`n_steps=1024`) | `256` (`buffer=200,000`) |
| **Update Schedule** | 10 epochs/rollout, `clip=0.2` | `train_freq=1`, `target=2,000` |
| **Exploration** | `ent_coef = 0.01` | $\varepsilon$: `1.0` → `0.02` (`30%` decay) |

*Note:* Changing `train_freq` from `4` to `1` in `dqn_sym_v3` increased gradient updates across 4 parallel environments from ~15k to ~62k, resolving early under-training crashes.

---

## 🚀 Quick Start

### 1. Install Dependencies
```bash
pip install pygame gymnasium numpy matplotlib stable-baselines3 torch
```

### 2. Run the Project
```bash
# Manual driving baseline (Arrows / A-D to steer, W-S for speed, R to reset)
python stage1_highway.py

# Random-action preview of the Gymnasium RL environment
python highway_env.py

# Train Symmetric PPO (v10) & watch the best model drive
python train_rl.py
python play_rl.py

# Train Symmetric DQN (sym v3) & watch the best model drive
python train_dqn.py
python play_dqn.py

# Run the paired 30-episode benchmark and generate logs/compare_ppo_vs_dqn.png
python compare_ppo_dqn.py
```

---

## 🔍 Limitations & Future Work

- **Unused Speed Control:** Both agents remain pinned at `MAX_SPEED = 6.50`; future reward shaping could incentivize adaptive braking in dense traffic.
- **Statistical Power:** Expand evaluation to $100+$ episodes across multiple training seeds with formal confidence intervals.
- **Partial Observability:** Incorporate frame stacking or recurrent policies (`LSTM`/`GRU`) to capture obstacle velocity trends.
- **Extended Baselines:** Benchmark **Double DQN**, **Dueling DQN**, and **SAC** using the same symmetry wrapper.

---

## 📄 License

This project is open-source and available under the **MIT License**.