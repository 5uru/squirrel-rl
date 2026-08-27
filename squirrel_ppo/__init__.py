# squirrel_ppo/__init__.py
# ---------------------------------------------------------------------
# Package « écureuil RL » : environnement vectorisé + PPO + curriculum.
# Ré-exporte toute l'API publique pour un import unique :
#     import squirrel_ppo as m
# ---------------------------------------------------------------------

from .config import (
    GRID, K_MAX, MAX_STEPS,
    STAGE_DENSITY, STAGE_SPEED, STAGE_THRESHOLD, STAGE_MIN_UPDATES,
)

from .env import (
    StateJIT,
    _reset_one, _reset_batch_all, reset_envs,
    get_obs, obs_batch, step_core, step_batch,
    _split_keys, _categorical, _fresh_keys,
)

from .networks import Actor, Critic, PPOTrainState, create_ppo_train_state

from .ppo import compute_gae_v, ppo_loss, update_ppo

from .curriculum import VectorizedCurriculum

from .rollout import collect_rollout_v

from .evaluate import evaluate_v

__all__ = [
    # config
    'GRID', 'K_MAX', 'MAX_STEPS',
    'STAGE_DENSITY', 'STAGE_SPEED', 'STAGE_THRESHOLD', 'STAGE_MIN_UPDATES',
    # env
    'StateJIT', '_reset_one', '_reset_batch_all', 'reset_envs',
    'get_obs', 'obs_batch', 'step_core', 'step_batch',
    '_split_keys', '_categorical', '_fresh_keys',
    # networks
    'Actor', 'Critic', 'PPOTrainState', 'create_ppo_train_state',
    # ppo
    'compute_gae_v', 'ppo_loss', 'update_ppo',
    # curriculum
    'VectorizedCurriculum',
    # rollout / evaluate
    'collect_rollout_v', 'evaluate_v',
]
