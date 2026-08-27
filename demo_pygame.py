# Démo Pygame : rejoue un modèle PPO entraîné sur chacune des 7 étapes,
# avec rendu graphique de la grille (écureuil / noix / prédateur / murs).
#
# Usage :
#   python demo_pygame.py                        # 7 étapes en séquence
#   python demo_pygame.py --stages 5,6,7         # étapes choisies
#   python demo_pygame.py --params ppo_params_best.pkl --fps 8
#
# Contrôles :
#   → / ← : changer d'étape    Espace : rejouer l'étape    Échap : quitter

import argparse
import pickle

import jax
import jax.numpy as jnp
import numpy as np
import pygame

import squirrel_ppo as m

# Couleurs
BG          = (250, 250, 250)
GRID_LINE   = (200, 200, 200)
EMPTY       = (255, 255, 255)
WALL_COLOR  = (60, 60, 70)
SQUIRREL    = (214, 122, 28)      # orange
NUT         = (40, 180, 40)       # vert
PREDATOR    = (200, 40, 40)       # rouge
HEADER_BG   = (30, 30, 40)
TEXT        = (245, 245, 245)
DIM_TEXT    = (180, 180, 190)

CELL = 56
MARGIN = 10
HEADER = 88
PAD = 12


def new_font(size, bold=False):
    return pygame.font.SysFont("helvetica,arial,dejavusans", size, bold=bold)


def load_actor(params_path):
    """Charge le réseau acteur. Retourne (apply_fn, params) ou (None, None)."""
    try:
        with open(params_path, 'rb') as f:
            saved = pickle.load(f)
        actor_params = saved['actor'] if isinstance(saved, dict) else saved[0]
        actor = m.Actor(action_dim=4)
        _ = actor.init(jax.random.PRNGKey(0),
                       jnp.ones((1, m.GRID, m.GRID, 4), jnp.float32))
        return actor.apply, actor_params
    except FileNotFoundError:
        print(f"⚠️  '{params_path}' introuvable -> politique ALÉATOIRE (visuel seulement)")
        return None, None
    except Exception as e:
        print(f"⚠️  Erreur chargement modèle ({e}) -> politique ALÉATOIRE")
        return None, None


def grid_cells(state):
    """Retourne une matrice GRID×GRID de types pour le rendu : 0 vide, 1 mur,
    2 écureuil, 3 noix, 4 prédateur."""
    cells = [['empty' for _ in range(m.GRID)] for _ in range(m.GRID)]
    walls = np.asarray(state.walls)
    for i in range(m.GRID):
        for j in range(m.GRID):
            if walls[i, j]:
                cells[i][j] = 'wall'
    sx, sy = int(state.squirrel_pos[0]), int(state.squirrel_pos[1])
    nx, ny = int(state.nut_pos[0]), int(state.nut_pos[1])
    cells[sx][sy] = 'squirrel'
    cells[nx][ny] = 'nut'
    if int(state.predator_pos[0]) >= 0:
        px, py = int(state.predator_pos[0]), int(state.predator_pos[1])
        cells[px][py] = 'predator'
    return cells


COLORS = {'empty': EMPTY, 'wall': WALL_COLOR, 'squirrel': SQUIRREL,
          'nut': NUT, 'predator': PREDATOR}


def pick_action(actor_apply, actor_params, obs, rng):
    if actor_apply is not None:
        logits = actor_apply(actor_params, obs[None, ...])
        return int(jnp.argmax(logits, axis=-1)[0])
    return int(jax.random.randint(rng, (), 0, 4))


def draw_state(screen, state, font_small, font_title, level, step, reward, status):
    screen.fill(HEADER_BG)

    gx = MARGIN
    gy = HEADER + MARGIN
    cells = grid_cells(state)

    # grille
    for i in range(m.GRID):
        for j in range(m.GRID):
            rect = pygame.Rect(gx + j * CELL, gy + i * CELL, CELL, CELL)
            pygame.draw.rect(screen, COLORS[cells[i][j]], rect)
            pygame.draw.rect(screen, GRID_LINE, rect, 1)

    # header : titre + étape
    stage = m.STAGE_DENSITY[level]
    speed = m.STAGE_SPEED[level]
    title = font_title.render(f"Étape {level} — distance {level} | "
                              f"murs {int(stage * 100)}% | "
                              f"prédateur {float(speed):.2f}", True, TEXT)
    screen.blit(title, (PAD, PAD))

    info = font_small.render(
        f"pas {step:>3}   récompense {reward:>7.1f}   {status}", True, DIM_TEXT)
    screen.blit(info, (PAD, PAD + 34))

    # légende
    legend = [('S', SQUIRREL, 'écureuil'), ('N', NUT, 'noix'),
              ('P', PREDATOR, 'prédateur'), ('#', WALL_COLOR, 'mur')]
    lx = PAD
    for label, color, name in legend:
        swatch = pygame.Rect(lx, HEADER - 28, 16, 16)
        pygame.draw.rect(screen, color, swatch)
        pygame.draw.rect(screen, GRID_LINE, swatch, 1)
        txt = font_small.render(f"{name}", True, DIM_TEXT)
        screen.blit(txt, (lx + 22, HEADER - 30))
        lx += 22 + txt.get_width() + 18

    pygame.display.flip()


def run_episode(screen, clock, level, actor_apply, actor_params, rng, fps):
    """Rejoue UN épisode à l'étape `level`. Retourne (success, quitter)."""
    font_small = new_font(16)
    font_title = new_font(20, bold=True)
    state = m._reset_one(rng, jnp.int32(level))
    done = False
    step = 0
    total_reward = 0.0
    status = "en cours…"

    while not done and step < m.MAX_STEPS:
        for event in pygame.event.get():
            if event.type == pygame.QUIT:
                return 0.0, True
            if event.type == pygame.KEYDOWN:
                if event.key == pygame.K_ESCAPE:
                    return 0.0, True
                if event.key == pygame.K_SPACE:      # rejouer l'étape
                    return None, False
                if event.key == pygame.K_RIGHT:
                    return 'next', False
                if event.key == pygame.K_LEFT:
                    return 'prev', False

        obs = m.get_obs(state)
        rng, srng = jax.random.split(rng)
        action = pick_action(actor_apply, actor_params, obs, srng)

        state, reward, done, success = m.step_core(state, jnp.array(action, jnp.int32))
        total_reward += float(reward)
        step += 1
        draw_state(screen, state, font_small, font_title, level, step,
                   total_reward, status)
        clock.tick(fps)

    # résultat final
    if success > 0:
        status = "✅ Noix atteinte !"
    elif step >= m.MAX_STEPS:
        status = "⏰ Temps limite"
    else:
        status = "☠️  Attrapé par le prédateur"

    # afficher qq frames figées sur le résultat
    for _ in range(max(fps * 2, 30)):
        draw_state(screen, state, font_small, font_title, level, step,
                   total_reward, status)
        clock.tick(fps)
        for event in pygame.event.get():
            if event.type == pygame.QUIT:
                return float(success), True
            if event.type == pygame.KEYDOWN:
                if event.key == pygame.K_ESCAPE:
                    return float(success), True
                if event.key == pygame.K_SPACE:
                    return None, False
                if event.key == pygame.K_RIGHT:
                    return 'next', False
                if event.key == pygame.K_LEFT:
                    return 'prev', False
    return float(success), False


def main():
    ap = argparse.ArgumentParser(description="Démo Pygame des 7 étapes")
    ap.add_argument('--params', type=str, default='model/ppo_params_best.pkl')
    ap.add_argument('--stages', type=str, default='1,2,3,4,5,6,7',
                    help="étapes à jouer, ex. '1,2,3'")
    ap.add_argument('--fps', type=int, default=6)
    ap.add_argument('--seed', type=int, default=0)
    args = ap.parse_args()

    stages = [int(s) for s in args.stages.split(',') if s.strip()]

    actor_apply, actor_params = load_actor(args.params)
    if actor_apply is not None:
        print(f"📦 Modèle chargé : {args.params}")
    print(f"🎮 Étapes : {stages} | touches : ← → naviguer, Espace rejouer, Échap quitter")

    pygame.init()
    width = m.GRID * CELL + 2 * MARGIN
    height = HEADER + m.GRID * CELL + 2 * MARGIN
    screen = pygame.display.set_mode((width, height))
    pygame.display.set_caption("Écureuil RL — démo PPO")
    clock = pygame.time.Clock()

    idx = 0
    while True:
        level = stages[idx]
        rng = jax.random.PRNGKey(args.seed * 1000 + idx)
        result, quit_ = run_episode(screen, clock, level, actor_apply, actor_params,
                                    rng, args.fps)
        if quit_:
            break
        if result == 'next':
            idx = min(idx + 1, len(stages) - 1)
        elif result == 'prev':
            idx = max(idx - 1, 0)
        elif result is None:
            pass  # rejouer (même idx)
        else:
            idx = min(idx + 1, len(stages) - 1)  # fin normale -> étape suivante

    pygame.quit()


if __name__ == "__main__":
    main()
