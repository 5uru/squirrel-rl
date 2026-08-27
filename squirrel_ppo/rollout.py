# Rollout vectorisé : collecte `num_steps` pas sur N envs en parallèle,
# avec auto-reset des envs terminés et suivi du curriculum.

import numpy as np
import jax
import jax.numpy as jnp

from .env import obs_batch, step_batch, reset_envs, _split_keys, _categorical, _fresh_keys



def collect_rollout_v(env_state, rng, state, curriculum, num_steps, n_envs):
    actor_apply = state.actor_state.apply_fn
    critic_apply = state.critic_state.apply_fn
    actor_params = state.actor_state.params
    critic_params = state.critic_state.params

    obs_buf, act_buf, logp_buf, rew_buf, done_buf, val_buf = [], [], [], [], [], []

    for _ in range(num_steps):
        obs = obs_batch(env_state)                       # (N,G,G,4)
        logits = actor_apply(actor_params, obs)          # (N,4)
        value = critic_apply(critic_params, obs).squeeze(-1)  # (N,)

        split = _split_keys(rng)          # (N,2,2)
        rng = split[..., 0]
        step_rng = split[..., 1]
        action = _categorical(step_rng, logits)
        log_prob = jax.nn.log_softmax(logits)[jnp.arange(n_envs), action]

        obs_buf.append(obs)
        act_buf.append(action)
        logp_buf.append(log_prob)
        val_buf.append(value)

        env_state, reward, done, success = step_batch(env_state, action)
        rew_buf.append(reward)
        done_buf.append(done)

        # Enregistrer les succès des épisodes terminés + auto-reset
        done_np = np.asarray(done)
        if done_np.any():
            success_np = np.asarray(success)
            dist_np = np.asarray(env_state.dist)  # niveau RÉEL de chaque env (avant reset)
            for n in np.where(done_np)[0]:
                curriculum.record(success_np[n],
                                  on_level=bool(dist_np[n] == curriculum.current_value))
            rng = _fresh_keys(rng)
            levels = curriculum.sample_levels(n_envs)
            env_state = reset_envs(env_state, done, rng, levels)

    # Bootstrap : valeur des états finaux (les envs terminés ont été reset,
    # mais leur `done` au dernier pas = 1 -> contributeur nul dans GAE).
    final_obs = obs_batch(env_state)
    next_values = critic_apply(critic_params, final_obs).squeeze(-1)

    batch = dict(
        obs=jnp.stack(obs_buf),          # (T,N,G,G,4)
        actions=jnp.stack(act_buf),      # (T,N)
        log_probs=jnp.stack(logp_buf),
        rewards=jnp.stack(rew_buf),
        dones=jnp.stack(done_buf),
        values=jnp.stack(val_buf),
        next_values=next_values,         # (N,)
    )
    return batch, env_state, rng
