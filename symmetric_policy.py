import torch as th
from stable_baselines3.common.policies import ActorCriticPolicy

from highway_env import NUM_SENSORS, IDX_SIDE_L, IDX_SIDE_R, IDX_X, IDX_VX

# Actions: 0 nothing | 1 left | 2 right | 3 faster | 4 slower
# In the mirrored world: only left <-> right
_SWAP = [0, 2, 1, 3, 4]


def mirror_obs(obs):
    """Mirrors the observation left <-> right (sensors + side distances + position + lateral velocity)."""
    o = obs.clone()
    o[:, :NUM_SENSORS] = th.flip(obs[:, :NUM_SENSORS], dims=[1])
    o[:, IDX_SIDE_L] = obs[:, IDX_SIDE_R]
    o[:, IDX_SIDE_R] = obs[:, IDX_SIDE_L]
    o[:, IDX_X] = -obs[:, IDX_X]
    o[:, IDX_VX] = -obs[:, IDX_VX]
    return o


class SymmetricActorCriticPolicy(ActorCriticPolicy):
    """
    A policy that is symmetric by design: the left decision in a given situation = the right decision in the mirrored situation.
    We compute the logits for the original and the mirrored situation and average them, so it can't learn a preference for either side.
    """

    def _raw(self, obs):
        features = self.extract_features(obs)
        latent_pi, latent_vf = self.mlp_extractor(features)
        return self.action_net(latent_pi), self.value_net(latent_vf)

    def _sym(self, obs):
        l1, v1 = self._raw(obs)
        l2, v2 = self._raw(mirror_obs(obs))
        logits = 0.5 * (l1 + l2[:, _SWAP])
        values = 0.5 * (v1 + v2)
        return logits, values

    def forward(self, obs, deterministic=False):
        logits, values = self._sym(obs)
        dist = self.action_dist.proba_distribution(action_logits=logits)
        actions = dist.get_actions(deterministic=deterministic)
        log_prob = dist.log_prob(actions)
        actions = actions.reshape((-1, *self.action_space.shape))
        return actions, values, log_prob

    def evaluate_actions(self, obs, actions):
        logits, values = self._sym(obs)
        dist = self.action_dist.proba_distribution(action_logits=logits)
        return values, dist.log_prob(actions), dist.entropy()

    def get_distribution(self, obs):
        logits, _ = self._sym(obs)
        return self.action_dist.proba_distribution(action_logits=logits)

    def predict_values(self, obs):
        return self._sym(obs)[1]