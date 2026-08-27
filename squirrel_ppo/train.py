# Boucle d'entraînement principale + CLI.

import csv
import os
import pickle

import numpy as np
import jax
import jax.numpy as jnp
import matplotlib
matplotlib.use('Agg')          # backend sans affichage (serveur headless)
import matplotlib.pyplot as plt

from .config import GRID
from .curriculum import VectorizedCurriculum
from .networks import PPOTrainState, create_ppo_train_state
from .ppo import compute_gae_v, update_ppo
from .rollout import collect_rollout_v
from .evaluate import evaluate_v
from .env import _reset_batch_all, _fresh_keys

# Dossier où sont sauvegardés les modèles entraînés / checkpoints
MODEL_DIR = "model"


def log_eval_csv(cfg, update, level, pure, real):
    """Ajoute une ligne d'évaluation au CSV `eval_history.csv`.

    Colonnes : update, level, nav_D1..nav_D7, real_D1..real_D7,
               caught_D1..caught_D7, timeout_D1..timeout_D7, real_mean.
    Écrit l'en-tête automatiquement si le fichier n'existe pas / est vide.
    """
    path = getattr(cfg, 'eval_csv', 'eval_history.csv')
    dists = sorted(real.keys())
    header = (['update', 'level']
              + [f'nav_D{d}' for d in dists]
              + [f'real_D{d}' for d in dists]
              + [f'caught_D{d}' for d in dists]
              + [f'timeout_D{d}' for d in dists]
              + ['real_mean'])
    row = [update, level]
    row += [f"{pure[d]['success']:.4f}" for d in dists]
    row += [f"{real[d]['success']:.4f}" for d in dists]
    row += [f"{real[d]['caught']:.4f}" for d in dists]
    row += [f"{real[d]['timeout']:.4f}" for d in dists]
    row += [f"{np.mean([real[d]['success'] for d in dists]):.4f}"]

    new_file = not os.path.exists(path) or os.path.getsize(path) == 0
    with open(path, 'a', newline='') as f:
        w = csv.writer(f)
        if new_file:
            w.writerow(header)
        w.writerow(row)


def train(cfg):
    os.makedirs(MODEL_DIR, exist_ok=True)
    action_dim = 4
    num_envs = cfg.num_envs
    num_steps = cfg.num_steps              # pas PAR ENV par rollout
    total_timesteps = cfg.total_timesteps  # pas réels (env × time)
    batch_size = cfg.batch_size
    num_epochs = cfg.num_epochs
    lr = cfg.lr

    curriculum = VectorizedCurriculum(
        min_val=1, max_val=7, window=cfg.window,
        success_threshold=cfg.success_threshold,
        consecutive_to_advance=2, regress_threshold=0.15,
        min_episodes=80, min_updates_per_level=cfg.min_updates_per_level,
        lower_replay_prob=0.25,
    )

    rollout_size = num_envs * num_steps
    num_minibatches = rollout_size // batch_size
    assert rollout_size % batch_size == 0, "num_envs*num_steps doit être divisible par batch_size"

    approx_total_updates = total_timesteps // rollout_size
    key = jax.random.PRNGKey(cfg.seed)
    state = create_ppo_train_state(key, action_dim, lr, approx_total_updates)

    # Démarrage à chaud optionnel
    if cfg.init_params:
        with open(cfg.init_params, 'rb') as f:
            saved = pickle.load(f)
        if isinstance(saved, dict):
            ap, cp = saved['actor'], saved['critic']
        else:
            ap, cp = saved
        state = PPOTrainState(state.actor_state.replace(params=ap),
                              state.critic_state.replace(params=cp))
        print(f"🔥 Poids rechargés depuis '{cfg.init_params}'")
        if isinstance(saved, dict) and 'level' in saved:
            curriculum.current_value = int(saved['level'])
            print(f"🎯 Curriculum repris à l'étape dist={curriculum.current_value}")

    if getattr(cfg, 'start_level', None) is not None:
        curriculum.current_value = cfg.start_level
        print(f"🎯 Curriculum forcé à l'étape dist={curriculum.current_value}")

    actor_apply = state.actor_state.apply_fn
    critic_apply = state.critic_state.apply_fn

    # Init des environnements (rng BATCHÉ (N,2), pas une clé scalaire)
    rng = jax.random.split(jax.random.PRNGKey(cfg.seed * 101 + 7), num_envs)
    levels = curriculum.sample_levels(num_envs)
    env_state = _reset_batch_all(_fresh_keys(rng), levels)

    level_history = []      # niveau du curriculum après chaque update
    eval_history = []       # (update, eval_mean) à chaque évaluation
    best_eval_mean = 0.0
    total_steps = 0
    update = 0
    print(f"🚀 PPO vectorisé | {num_envs} envs | {rollout_size} pas/rollout | {jax.devices()}")

    while total_steps < total_timesteps:
        update += 1
        batch, env_state, rng = collect_rollout_v(
            env_state, rng, state, curriculum, num_steps, num_envs)
        total_steps += rollout_size
        curriculum.on_update()
        level_history.append(curriculum.current_value)

        # Aplatir (T,N) -> (T*N,)
        T, N = num_steps, num_envs
        obs_flat = batch['obs'].reshape(T * N, GRID, GRID, 4)
        actions_flat = batch['actions'].reshape(T * N)
        logp_flat = batch['log_probs'].reshape(T * N)

        advantages, returns = compute_gae_v(
            batch['rewards'], batch['values'], batch['dones'], batch['next_values'])
        adv_flat = advantages.reshape(T * N)
        ret_flat = returns.reshape(T * N)

        # Mise à jour PPO (plusieurs époques / minibatchs)
        indices = np.arange(T * N)
        last_metrics = None
        for _ in range(num_epochs):
            np.random.shuffle(indices)
            for mb in range(num_minibatches):
                mb_idx = jnp.array(indices[mb * batch_size:(mb + 1) * batch_size])
                state, metrics = update_ppo(
                    state, obs_flat[mb_idx], actions_flat[mb_idx], logp_flat[mb_idx],
                    adv_flat[mb_idx], ret_flat[mb_idx], actor_apply, critic_apply)
                last_metrics = metrics

        if update % cfg.log_interval == 0 and last_metrics is not None:
            loss, a_l, c_l, ent, kl = [float(m) for m in last_metrics]
            print(f"Upd {update:>6} | dist {curriculum.current_value} | "
                  f"loss {loss: .3f} | pol {a_l: .3f} | val {c_l: .3f} | "
                  f"ent {ent:.3f} | KL {kl:.4f}")

        # Checkpoint périodique
        if update % 50 == 0:
            with open(os.path.join(MODEL_DIR, 'ppo_checkpoint.pkl'), 'wb') as f:
                pickle.dump({'actor': state.actor_state.params,
                             'critic': state.critic_state.params,
                             'level': curriculum.current_value}, f)

        # Évaluation + avancement du curriculum (piloté par le GREEDY)
        if update % cfg.eval_interval == 0:
            stages = list(range(1, curriculum.max_val + 1))
            pure = evaluate_v(state, jax.random.PRNGKey(update * 997 + 13),
                              stages, realistic=False)
            real = evaluate_v(state, jax.random.PRNGKey(update * 997 + 17),
                              stages, realistic=True)

            # Ligne lisible sur stdout : taux de réussite nav / réel
            pure_parts = "  ".join(f"D{d}={pure[d]['success']:.2f}" for d in stages)
            real_parts = "  ".join(f"D{d}={real[d]['success']:.2f}" for d in stages)
            print(f"🔍 Éval (update {update}) nav: {pure_parts}")
            print(f"                    réel: {real_parts}")

            # Enregistrement STRUCTURÉ (CSV) pour tracer la courbe d'évolution
            # plus finement (succès + cause d'échec : capturé / timeout).
            log_eval_csv(cfg, update, curriculum.current_value, pure, real)

            eval_mean = float(np.mean([real[d]['success'] for d in stages]))
            eval_history.append((update, eval_mean))
            if eval_mean > best_eval_mean:
                best_eval_mean = eval_mean
                with open(os.path.join(MODEL_DIR, 'ppo_params_best.pkl'), 'wb') as f:
                    pickle.dump({'actor': state.actor_state.params,
                                 'critic': state.critic_state.params,
                                 'level': curriculum.current_value}, f)
                print(f"   🏆 nouveau meilleur modèle (réel {eval_mean:.2f})")

            stage_rate = real[curriculum.current_value]['success']
            curriculum.greedy_result(stage_rate)
            if curriculum.should_advance():
                curriculum.advance()
            elif curriculum.should_regress(stage_rate):
                curriculum.regress()

        if curriculum.is_mastery_complete():
            print("🎓 Curriculum terminé : toutes les étapes maîtrisées !")
            break

    print("✅ Entraînement terminé")
    with open(os.path.join(MODEL_DIR, 'ppo_params.pkl'), 'wb') as f:
        pickle.dump({'actor': state.actor_state.params,
                     'critic': state.critic_state.params,
                     'level': curriculum.current_value}, f)
    print(f"💾 modèle final dans '{MODEL_DIR}/ppo_params.pkl'")

    # Courbes d'apprentissage
    try:
        fig, axes = plt.subplots(1, 2, figsize=(12, 4))
        axes[0].plot(level_history, drawstyle='steps-post')
        axes[0].set_title("Progression du curriculum")
        axes[0].set_xlabel("Update PPO")
        axes[0].set_ylabel("Étape (distance)")
        axes[0].set_ylim(0, curriculum.max_val + 0.5)
        if eval_history:
            upds, means = zip(*eval_history)
            axes[1].plot(upds, means, marker='o')
            axes[1].set_title("Évaluation greedy moyenne (D1..D7)")
            axes[1].set_xlabel("Update PPO")
            axes[1].set_ylabel("Taux de succès moyen")
            axes[1].set_ylim(0, 1.05)
        plt.tight_layout()
        plt.savefig('learning_curves_ppo.png', dpi=120)
        print("📈 Courbes sauvegardées dans 'learning_curves_ppo.png'")
    except Exception as e:
        print(f"⚠️ Impossible de générer les courbes : {e}")


def main():
    import argparse
    parser = argparse.ArgumentParser(description="PPO vectorisé (vmap) + curriculum par étapes")
    parser.add_argument('--num-envs', type=int, default=128)
    parser.add_argument('--num-steps', type=int, default=128, help="pas par env par rollout")
    parser.add_argument('--total-timesteps', type=int, default=30_000_000)
    parser.add_argument('--batch-size', type=int, default=1024)
    parser.add_argument('--num-epochs', type=int, default=4)
    parser.add_argument('--lr', type=float, default=2.5e-4)
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--window', type=int, default=200)
    parser.add_argument('--success-threshold', type=float, default=0.4)
    parser.add_argument('--min-updates-per-level', type=int, default=20)
    parser.add_argument('--init-params', type=str, default=None)
    parser.add_argument('--start-level', type=int, default=None)
    parser.add_argument('--log-interval', type=int, default=50)
    parser.add_argument('--eval-interval', type=int, default=25,
                        help="espacement (en updates) de l'évaluation greedy "
                             "(pilote l'avancement du curriculum)")
    parser.add_argument('--eval-csv', type=str, default='eval_history.csv',
                        help="fichier CSV où tracer l'évaluation (succès/caught/timeout)")
    args = parser.parse_args()
    print(f"Appareils JAX : {jax.devices()}")
    train(args)


if __name__ == "__main__":
    main()
