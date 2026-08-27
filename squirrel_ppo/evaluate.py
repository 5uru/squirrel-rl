# squirrel_ppo/evaluate.py
# ---------------------------------------------------------------------
# Évaluation greedy vectorisée, AVEC détail de la cause d'échec.
#
# `realistic=False` : navigation pure (sans murs/prédateur).
# `realistic=True`  : difficulté RÉELLE de l'étape (murs + prédateur).
#
# Retourne, par distance, un dict :
#   {'success': taux de réussite, 'caught': taux capturé, 'timeout': taux limite}
# ---------------------------------------------------------------------
import jax
import jax.numpy as jnp

from .config import GRID, MAX_STEPS
from .env import _reset_batch_all, obs_batch, step_batch


def evaluate_v(state, rng, dists, n_envs=64, realistic=False):
    actor_apply = state.actor_state.apply_fn
    actor_params = state.actor_state.params
    results = {}
    for dist in dists:
        rng, rk = jax.random.split(rng)
        keys = jax.random.split(rk, n_envs)
        levels = jnp.full((n_envs,), dist, jnp.int32)
        env_state = _reset_batch_all(keys, levels)
        if not realistic:
            # éval sans murs ni prédateur (mesure la navigation pure)
            env_state = env_state._replace(
                walls=jnp.zeros_like(env_state.walls),
                predator_pos=jnp.full((n_envs, 2), -1, jnp.int32),
                predator_speed=jnp.zeros((n_envs,)),
            )

        finished = jnp.zeros((n_envs,), bool)
        succ = jnp.zeros((n_envs,))
        caught = jnp.zeros((n_envs,))
        timeout = jnp.zeros((n_envs,))

        for _ in range(MAX_STEPS):
            obs = obs_batch(env_state)
            logits = actor_apply(actor_params, obs)
            action = jnp.argmax(logits, axis=-1)
            env_state, _, done, success = step_batch(env_state, action)

            new_done = done & ~finished
            succ = jnp.where(new_done & (success > 0.5), 1.0, succ)
            # échec sans atteindre la noix : capturé (avant la limite) ou timeout
            caught = jnp.where(new_done & (success <= 0.5)
                               & (env_state.step_count < MAX_STEPS), 1.0, caught)
            timeout = jnp.where(new_done & (env_state.step_count >= MAX_STEPS), 1.0, timeout)
            finished = finished | done
            if bool(jnp.all(finished)):
                break

        results[dist] = {
            'success': float(jnp.mean(succ)),
            'caught': float(jnp.mean(caught)),
            'timeout': float(jnp.mean(timeout)),
        }
    return results


def success_rates(results):
    """Assistant : {dist: taux de réussite} à partir du dict détaillé."""
    return {d: v['success'] for d, v in results.items()}
