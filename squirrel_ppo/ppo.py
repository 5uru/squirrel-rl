# Cœur PPO : GAE vectorisé, fonction de perte et mise à jour.

import jax
import jax.numpy as jnp
import optax

from .networks import PPOTrainState


# GAE VECTORISÉ : carry de dimension (N,), scan sur l'axe temps T
@jax.jit
def compute_gae_v(rewards, values, dones, next_values, gamma=0.99, lam=0.95):
    """rewards, values, dones : (T, N). next_values : (N,). Retourne (T, N)."""
    T = rewards.shape[0]
    N = rewards.shape[1]

    def scan_fn(gae_prev, t_rev):
        t = T - 1 - t_rev
        nonterminal = 1.0 - dones[t].astype(jnp.float32)
        next_val = jnp.where(t == T - 1,
                             next_values,
                             values[jnp.minimum(t + 1, T - 1)]) * nonterminal
        delta = rewards[t] + gamma * next_val - values[t]
        gae = delta + gamma * lam * nonterminal * gae_prev
        return gae, gae

    _, adv_rev = jax.lax.scan(scan_fn, jnp.zeros(N), jnp.arange(T))
    advantages = adv_rev[::-1]
    returns = advantages + values
    return advantages, returns


# Fonction de perte PPO (acteur + critique)
@jax.jit(static_argnames=('actor_apply', 'critic_apply'))
def ppo_loss(actor_params, critic_params, actor_apply, critic_apply,
             obs, actions, old_log_probs, advantages, returns,
             epsilon=0.2, entropy_coef=0.01, value_coef=0.5):
    advantages = (advantages - advantages.mean()) / (advantages.std() + 1e-8)
    logits = actor_apply(actor_params, obs)
    log_probs_all = jax.nn.log_softmax(logits)
    new_log_probs = log_probs_all[jnp.arange(actions.shape[0]), actions]
    ratio = jnp.exp(new_log_probs - old_log_probs)
    surr1 = ratio * advantages
    surr2 = jnp.clip(ratio, 1.0 - epsilon, 1.0 + epsilon) * advantages
    actor_loss = -jnp.minimum(surr1, surr2).mean()

    probs = jax.nn.softmax(logits)
    entropy = -jnp.sum(probs * log_probs_all, axis=-1).mean()
    actor_loss -= entropy_coef * entropy

    values = critic_apply(critic_params, obs).squeeze(-1)
    critic_loss = optax.huber_loss(values, returns).mean() * value_coef
    total_loss = actor_loss + critic_loss
    approx_kl = ((ratio - 1.0) - jnp.log(ratio)).mean()
    return total_loss, (actor_loss, critic_loss, entropy, approx_kl)


@jax.jit(static_argnames=('actor_apply', 'critic_apply'))
def update_ppo(state, obs, actions, old_log_probs, advantages, returns,
               actor_apply, critic_apply, epsilon=0.2, entropy_coef=0.01, value_coef=0.5):
    grad_fn = jax.value_and_grad(ppo_loss, argnums=(0, 1), has_aux=True)
    (loss, aux), (actor_grads, critic_grads) = grad_fn(
        state.actor_state.params, state.critic_state.params,
        actor_apply, critic_apply,
        obs, actions, old_log_probs, advantages, returns,
        epsilon, entropy_coef, value_coef,
    )
    new_actor_state = state.actor_state.apply_gradients(grads=actor_grads)
    new_critic_state = state.critic_state.apply_gradients(grads=critic_grads)
    return PPOTrainState(new_actor_state, new_critic_state), (loss,) + aux
