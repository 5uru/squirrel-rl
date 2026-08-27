# Réseaux PPO (acteur & critique) + état d'entraînement.
# Architecture : CNN 3 couches + MLP, initialisation ORTHOGONALE (pratique
# RL standard, stabilise PPO/entropie) + LayerNorm avant les têtes de sortie.

import jax
import jax.numpy as jnp
import optax
from flax import linen as nn
from flax.training import train_state
from typing import NamedTuple

from .config import GRID

_ORTH = jax.nn.initializers.orthogonal(jnp.sqrt(2.0))


class Actor(nn.Module):
    action_dim: int

    @nn.compact
    def __call__(self, x):
        x = nn.Conv(features=64, kernel_size=(3, 3), padding='SAME', kernel_init=_ORTH)(x)
        x = nn.relu(x)
        x = nn.Conv(features=128, kernel_size=(3, 3), strides=(2, 2), padding='SAME', kernel_init=_ORTH)(x)
        x = nn.relu(x)
        x = nn.Conv(features=128, kernel_size=(3, 3), strides=(2, 2), padding='SAME', kernel_init=_ORTH)(x)
        x = nn.relu(x)
        x = x.reshape((x.shape[0], -1))
        x = nn.Dense(256, kernel_init=_ORTH)(x)
        x = nn.relu(x)
        x = nn.LayerNorm()(x)
        return nn.Dense(self.action_dim, kernel_init=_ORTH)(x)


class Critic(nn.Module):
    @nn.compact
    def __call__(self, x):
        x = nn.Conv(features=64, kernel_size=(3, 3), padding='SAME', kernel_init=_ORTH)(x)
        x = nn.relu(x)
        x = nn.Conv(features=128, kernel_size=(3, 3), strides=(2, 2), padding='SAME', kernel_init=_ORTH)(x)
        x = nn.relu(x)
        x = nn.Conv(features=128, kernel_size=(3, 3), strides=(2, 2), padding='SAME', kernel_init=_ORTH)(x)
        x = nn.relu(x)
        x = x.reshape((x.shape[0], -1))
        x = nn.Dense(256, kernel_init=_ORTH)(x)
        x = nn.relu(x)
        x = nn.LayerNorm()(x)
        return nn.Dense(1, kernel_init=_ORTH)(x)


class PPOTrainState(NamedTuple):
    actor_state: train_state.TrainState
    critic_state: train_state.TrainState


def create_ppo_train_state(key, action_dim, lr, total_updates):
    actor_key, critic_key = jax.random.split(key)
    dummy = jnp.ones((1, GRID, GRID, 4), dtype=jnp.float32)
    actor = Actor(action_dim=action_dim)
    critic = Critic()
    actor_params = actor.init(actor_key, dummy)
    critic_params = critic.init(critic_key, dummy)

    lr_schedule = optax.linear_schedule(lr, lr * 0.1, max(total_updates, 1))
    tx = lambda: optax.chain(optax.clip_by_global_norm(0.5), optax.adam(lr_schedule))
    actor_state = train_state.TrainState.create(apply_fn=actor.apply, params=actor_params, tx=tx())
    critic_state = train_state.TrainState.create(apply_fn=critic.apply, params=critic_params, tx=tx())
    return PPOTrainState(actor_state, critic_state)
