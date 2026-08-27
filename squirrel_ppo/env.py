# Environnement vectorisé (pur JAX, vmap-able).
# Structure d'un état BATCHÉ (tous les champs ont une dimension N en tête) :
#   squirrel_pos (N,2)  nut_pos (N,2)  predator_pos (N,2)  walls (N,G,G)
#   step_count (N,)  key (N,2)  dist/density/zigzag/predator_speed (N,)

import chex
import jax
import jax.numpy as jnp
from typing import NamedTuple

from .config import GRID, K_MAX, MAX_STEPS, STAGE_DENSITY, STAGE_SPEED


# État (par environnement)
class StateJIT(NamedTuple):
    squirrel_pos: chex.Array
    prev_pos: chex.Array          # position à t-2 (pour détecter l'oscillation)
    nut_pos: chex.Array
    walls: chex.Array
    predator_pos: chex.Array
    step_count: chex.Array
    key: chex.PRNGKey
    dist: chex.Array
    density: chex.Array
    zigzag: chex.Array
    predator_speed: chex.Array


# Génération d'un état (pur JAX, vmap-able)
def _reset_one(key, level):
    """Génère UN état pour une grille donnée la distance `level` (1..7)."""
    k1, k2, k3, k4, k5 = jax.random.split(key, 5)
    total = GRID * GRID
    density = STAGE_DENSITY[level]
    speed = STAGE_SPEED[level]

    k1a, k1b = jax.random.split(k1)
    start_x = jax.random.randint(k1a, (), 0, GRID)
    start_y = jax.random.randint(k1b, (), 0, GRID)
    start = jnp.array([start_x, start_y])

    d = level  # la distance = l'étape
    idx = jnp.arange(total)
    gx = idx // GRID
    gy = idx % GRID

    # Noix : cellule à distance de Manhattan EXACTEMENT d
    dists = jnp.abs(gx - start_x) + jnp.abs(gy - start_y)
    mask = (dists == d).astype(jnp.float32)
    nut_flat = jax.random.choice(k2, total, p=mask)
    nut = jnp.array([nut_flat // GRID, nut_flat % GRID])

    # Chemin en L (horizontal puis vertical) : à PROTÉGER des murs
    xmin = jnp.minimum(start_x, nut[0]); xmax = jnp.maximum(start_x, nut[0])
    ymin = jnp.minimum(start_y, nut[1]); ymax = jnp.maximum(start_y, nut[1])
    seg1 = (gy == start_y) & (gx >= xmin) & (gx <= xmax)
    seg2 = (gx == nut[0]) & (gy >= ymin) & (gy <= ymax)
    path_mask = seg1 | seg2

    is_start = (gx == start_x) & (gy == start_y)
    is_nut = (gx == nut[0]) & (gy == nut[1])
    # voisinage 4-connexe du départ et de la noix : exclu des murs pour garantir
    # que l'écureuil peut TOUJOURS bouger au 1er pas et atteindre la noix par
    # n'importe quel côté (jamais de spawn enclavé / noix scellée).
    nb_start = ((gx == start_x) & (jnp.abs(gy - start_y) == 1)) | \
               ((gy == start_y) & (jnp.abs(gx - start_x) == 1))
    nb_nut = ((gx == nut[0]) & (jnp.abs(gy - nut[1]) == 1)) | \
             ((gy == nut[1]) & (jnp.abs(gx - nut[0]) == 1))
    cand = (~path_mask) & (~is_start) & (~is_nut) & (~nb_start) & (~nb_nut)
    cand_w = cand.astype(jnp.float32)

    # Murs : échantillon de K_MAX cellules valides, on garde les premiers
    num_walls = jnp.minimum(jnp.int32(jnp.floor(total * density)), K_MAX)
    chosen = jax.random.choice(k3, total, shape=(K_MAX,), replace=False, p=cand_w)
    keep = jnp.arange(K_MAX) < num_walls
    wall = jnp.zeros(total, dtype=bool).at[chosen].set(keep)

    # Prédateur : cellule LIBRE **hors du chemin direct**, à distance >=
    # MIN_PRED_CLEAR du départ ET de la noix. Le chemin L reste donc libre ->
    # une solution existe TOUJOURS (suivre le chemin), et l'écureuil ne spawn
    # jamais collé au prédateur.
    MIN_PRED_CLEAR = 3

    # Point milieu du chemin en L : repli sûr (cellule toujours non-mur).
    dx = nut[0] - start_x
    dy = nut[1] - start_y
    adx = jnp.abs(dx)
    ady = jnp.abs(dy)
    mid = d // 2
    on_h = mid <= adx
    mx = jnp.where(on_h, start_x + jnp.sign(dx) * mid, nut[0])
    my = jnp.where(on_h, start_y, start_y + jnp.sign(dy) * (mid - adx))
    mid_pred = jnp.array([mx, my])

    free_mask = cand & (~wall)                     # libre = pas mur/path/départ/noix
    dist_start = jnp.abs(gx - start_x) + jnp.abs(gy - start_y)
    dist_nut = jnp.abs(gx - nut[0]) + jnp.abs(gy - nut[1])
    clearance = (dist_start >= MIN_PRED_CLEAR) & (dist_nut >= MIN_PRED_CLEAR)
    pred_mask = (free_mask & clearance).astype(jnp.float32)

    any_valid = pred_mask.sum() > 0.5
    sampled = jax.random.choice(k4, total, p=pred_mask)
    sampled_cell = jnp.array([sampled // GRID, sampled % GRID])
    pred_cell = jnp.where(any_valid, sampled_cell, mid_pred)
    pred = jnp.where(level >= 5, pred_cell, jnp.array([-1, -1]))

    # garde-fou : ne jamais poser le prédateur sur départ / noix
    pred = jnp.where(jnp.all(pred == start), jnp.array([1, 1]), pred)
    pred = jnp.where(jnp.all(pred == nut), jnp.array([1, 1]), pred)

    return StateJIT(
        squirrel_pos=start,
        prev_pos=start,           # à t=0, prev == courant (pas de faux backtrack)
        nut_pos=nut,
        walls=wall.reshape(GRID, GRID),
        predator_pos=pred,
        step_count=jnp.int32(0),
        key=k5,
        dist=d,
        density=density,
        zigzag=jnp.int32(0),
        predator_speed=speed,
    )


_reset_batch_all = jax.jit(jax.vmap(_reset_one))


@jax.jit
def reset_envs(env_state, done, new_keys, levels):
    """Réinitialise (in-place) uniquement les envs terminés (`done` = True)."""
    fresh = jax.vmap(_reset_one)(new_keys, levels)

    def select(old, new):
        cond = done.reshape(done.shape + (1,) * (old.ndim - 1))
        return jnp.where(cond, new, old)

    return jax.tree.map(select, env_state, fresh)


# Observation (4 canaux) — batched via vmap
@jax.jit
def get_obs(state: StateJIT) -> chex.Array:
    obs = jnp.zeros((GRID, GRID, 4), dtype=jnp.float32)
    obs = obs.at[state.squirrel_pos[0], state.squirrel_pos[1], 0].set(1.0)
    obs = obs.at[state.nut_pos[0], state.nut_pos[1], 1].set(1.0)
    obs = obs.at[:, :, 2].set(state.walls.astype(jnp.float32))

    predator_present = state.predator_pos[0] >= 0

    def add_predator(o):
        px, py = state.predator_pos.astype(jnp.int32)
        return o.at[px, py, 3].set(1.0)

    return jax.lax.cond(predator_present, add_predator, lambda o: o, obs)


obs_batch = jax.jit(jax.vmap(get_obs))


# Step (pur JAX, vmap-able) : renvoie (state, reward, done, success)
@jax.jit
def step_core(state: StateJIT, action: chex.Array):
    key, subkey = jax.random.split(state.key)

    x, y = state.squirrel_pos
    x = jnp.where(action == 0, jnp.maximum(0, x - 1), x)
    x = jnp.where(action == 1, jnp.minimum(GRID - 1, x + 1), x)
    y = jnp.where(action == 2, jnp.maximum(0, y - 1), y)
    y = jnp.where(action == 3, jnp.minimum(GRID - 1, y + 1), y)
    new_pos = jnp.array([x, y])
    is_wall = state.walls[x, y]
    new_pos = jnp.where(is_wall, state.squirrel_pos, new_pos)

    # Récompense façonnée UNILATÉRALE : on récompense SEULEMENT le rapprochement
    # de la noix (progress >= 0). On ne pénalise JAMAIS un éloignement.
    reward = -0.02
    # Pénalité EXPLICITE de collision mur : dissocie "bloqué par un mur" du
    # "contournement" (signal clé contre le comportement figé).
    reward = jnp.where(is_wall, reward - 0.3, reward)
    old_dist = jnp.sum(jnp.abs(state.squirrel_pos - state.nut_pos))
    new_dist = jnp.sum(jnp.abs(new_pos - state.nut_pos))
    progress = jnp.maximum(0.0, old_dist - new_dist)
    reward += progress * 0.2

    squirrel_pos = new_pos
    reached_nut = jnp.all(squirrel_pos == state.nut_pos)
    reward = jnp.where(reached_nut, reward + 10.0, reward)
    done = reached_nut

    # Pénalité d'OSCILLATION (backtrack A->B->A)
    # On pénalise le retour à la cellule occupée à t-2 : casse les cycles en 2
    # cases où l'agent fait un pas dans un sens puis revient indéfiniment (le
    # shaping unilatéral ne distingue pas deux détours symétriques -> 0 signal).
    backtrack = (squirrel_pos[0] == state.prev_pos[0]) & \
                (squirrel_pos[1] == state.prev_pos[1]) & \
                (~jnp.all(squirrel_pos == state.squirrel_pos))
    reward = jnp.where(backtrack, reward - 0.3, reward)

    predator_speed = state.predator_speed
    predator_pos = state.predator_pos
    predator_present = state.predator_pos[0] >= 0   # niveau >= 5 : le prédateur EXISTE
    dx = jnp.sign(squirrel_pos[0] - predator_pos[0])
    dy = jnp.sign(squirrel_pos[1] - predator_pos[1])
    new_predator = predator_pos + jnp.array([dx, dy])
    in_bounds = (0 <= new_predator[0]) & (new_predator[0] < GRID) & \
                (0 <= new_predator[1]) & (new_predator[1] < GRID)
    safe_pred = jnp.clip(new_predator, 0, GRID - 1)
    is_wall_pred = state.walls[safe_pred[0], safe_pred[1]]
    valid_move = in_bounds & (~is_wall_pred)

    # Le MOUVEMENT reste gouverné par la vitesse (peut être 0 : prédateur
    # statique). La PRÉSENCE (pénalité / capture / shaping) dépend seulement
    # de `predator_present`.
    move_predator = jax.random.uniform(subkey) < predator_speed
    should_move = predator_present & move_predator
    new_predator = jnp.where(should_move & valid_move, new_predator, predator_pos)
    predator_pos_final = jnp.where(predator_present, new_predator, predator_pos)

    pred_dist = jnp.sum(jnp.abs(squirrel_pos - predator_pos_final))

    # Shaping anti-prédateur : s'éloigner de la menace est récompensé à CHAQUE
    # pas (signal directionnel). Échelle 0.25.
    old_pred_dist = jnp.sum(jnp.abs(state.squirrel_pos - state.predator_pos))
    new_pred_dist_squirrel = jnp.sum(jnp.abs(squirrel_pos - state.predator_pos))
    reward = jnp.where(predator_present,
                       reward + (new_pred_dist_squirrel - old_pred_dist) * 0.25,
                       reward)

    # Pénalité de proximité élargie (rayon 3) : alerte PRÉCOCE.
    reward = jnp.where(predator_present & (pred_dist <= 3),
                       reward - (4 - pred_dist) * 0.25,
                       reward)
    caught = jnp.all(squirrel_pos == predator_pos_final) & predator_present
    reward = jnp.where(caught, reward - 10.0, reward)
    done = done | caught

    step_count = state.step_count + 1
    done = done | (step_count >= MAX_STEPS)

    new_state = StateJIT(
        squirrel_pos=squirrel_pos,
        prev_pos=state.squirrel_pos,   # la position courante devient prev à t+1
        nut_pos=state.nut_pos,
        walls=state.walls,
        predator_pos=predator_pos_final,
        step_count=step_count,
        key=key,
        dist=state.dist,
        density=state.density,
        zigzag=state.zigzag,
        predator_speed=state.predator_speed,
    )
    success = jnp.where(reached_nut, 1.0, 0.0)
    return new_state, reward, done, success


step_batch = jax.jit(jax.vmap(step_core))

# Helpers PRNG batchés (split/categorical n'acceptent qu'UNE clé)
_split_keys   = jax.jit(jax.vmap(jax.random.split))                       # (N,2) -> (N,2,2)
_categorical  = jax.jit(jax.vmap(jax.random.categorical))                 # ((N,2),(N,K)) -> (N,)
_fresh_keys   = jax.jit(lambda k: jax.vmap(jax.random.split)(k)[..., 0])  # (N,2) -> (N,2)
