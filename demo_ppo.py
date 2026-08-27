# Démo : charge un modèle entraîné (ppo_params_best.pkl par défaut) et rejoue
# une partie avec rendu de la grille (murs + prédateur + écureuil + noix).
#
# Usage :
#   python demo_ppo.py                      # difficulté moyenne (étape 5)
#   python demo_ppo.py --level 7            # prédateur rapide + murs 15 %
#   python demo_ppo.py --params ppo_params.pkl --episodes 3


import argparse
import pickle

import jax
import jax.numpy as jnp
import numpy as np

import squirrel_ppo as m

# Légende :
#   S = écureuil   N = noix   # = mur   P = prédateur   . = vide
_SYM = {0: '.', 1: '#', 2: 'S', 3: 'N', 4: 'P'}


def render_state(state):
    """Affiche UN état (StateJIT non batché) en ASCII."""
    grid = [['.' for _ in range(m.GRID)] for _ in range(m.GRID)]
    walls = np.asarray(state.walls)
    for i in range(m.GRID):
        for j in range(m.GRID):
            if walls[i, j]:
                grid[i][j] = '#'
    sx, sy = int(state.squirrel_pos[0]), int(state.squirrel_pos[1])
    nx, ny = int(state.nut_pos[0]), int(state.nut_pos[1])
    grid[sx][sy] = 'S'
    grid[nx][ny] = 'N'
    if int(state.predator_pos[0]) >= 0:
        px, py = int(state.predator_pos[0]), int(state.predator_pos[1])
        grid[px][py] = 'P'
    print('-' * (m.GRID * 2))
    for row in grid:
        print(' '.join(row))
    print('-' * (m.GRID * 2))


def run_episode(actor_apply, actor_params, key, level, verbose=True):
    state = m._reset_one(key, jnp.int32(level))
    done = False
    step = 0
    total_reward = 0.0
    if verbose:
        print(f"\n=== Épisode (étape {level} : murs "
              f"{float(m.STAGE_DENSITY[level]):.0%} / prédateur "
              f"{float(m.STAGE_SPEED[level]):.2f}) ===")
        render_state(state)

    while not done and step < m.MAX_STEPS:
        obs = m.get_obs(state)
        logits = actor_apply(actor_params, obs[None, ...])
        action = int(jnp.argmax(logits, axis=-1)[0])
        state, reward, done, success = m.step_core(state, jnp.array(action, jnp.int32))
        total_reward += float(reward)
        step += 1
        if verbose:
            render_state(state)

    if verbose:
        if success > 0:
            print(f"✅ Noix atteinte en {step} pas (récompense {total_reward:.1f})")
        elif step >= m.MAX_STEPS:
            print(f"⏰ Temps limite atteint en {step} pas (récompense {total_reward:.1f})")
        else:
            print(f"☠️  Attrapé par le prédateur en {step} pas (récompense {total_reward:.1f})")
    return float(success)


def main():
    ap = argparse.ArgumentParser(description="Rejoue un modèle PPO entraîné")
    ap.add_argument('--params', type=str, default='model/ppo_params_best.pkl')
    ap.add_argument('--level', type=int, default=5,
                    help="étape de difficulté (1..7)")
    ap.add_argument('--episodes', type=int, default=1)
    ap.add_argument('--seed', type=int, default=0)
    args = ap.parse_args()

    with open(args.params, 'rb') as f:
        saved = pickle.load(f)
    if isinstance(saved, dict):
        actor_params, _ = saved['actor'], saved['critic']
    else:
        actor_params, _ = saved

    # Reconstruire l'apply_fn de l'acteur (initalisation factice, les poids
    # chargés écrasent tout).
    actor = m.Actor(action_dim=4)
    _ = actor.init(jax.random.PRNGKey(0), jnp.ones((1, m.GRID, m.GRID, 4), jnp.float32))
    actor_apply = actor.apply

    print(f"📦 Modèle chargé : {args.params} (niveau sauvegardé : {saved.get('level', '?')})")

    results = []
    for ep in range(args.episodes):
        key = jax.random.PRNGKey(args.seed * 1000 + ep)
        results.append(run_episode(actor_apply, actor_params, key, args.level))

    if args.episodes > 1:
        print(f"\n📊 Taux de succès sur {args.episodes} épisodes : "
              f"{np.mean(results):.2f}")


if __name__ == "__main__":
    main()
