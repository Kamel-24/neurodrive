import torch as th
from stable_baselines3.dqn.policies import DQNPolicy, QNetwork

from symmetric_policy import mirror_obs, _SWAP


class SymmetricQNetwork(QNetwork):
    """
    Q-Network متماثلة بالتصميم:
    Q(obs) = 0.5 * ( Q_raw(obs) + swap_LR( Q_raw(mirror_obs(obs)) ) )
    """

    def forward(self, obs: th.Tensor) -> th.Tensor:
        features_orig = self.extract_features(obs, self.features_extractor)
        q_orig = self.q_net(features_orig)

        obs_mirrored = mirror_obs(obs)
        features_mir = self.extract_features(obs_mirrored, self.features_extractor)
        q_mir = self.q_net(features_mir)

        return 0.5 * (q_orig + q_mir[:, _SWAP])


class SymmetricDQNPolicy(DQNPolicy):
    """سياسة DQN متماثلة يمين <-> شمال لضمان مقارنة عادلة مع PPO (v10)."""

    def make_q_net(self) -> QNetwork:
        net_args = self._update_features_extractor(
            self.net_args, features_extractor=None
        )
        return SymmetricQNetwork(**net_args).to(self.device)