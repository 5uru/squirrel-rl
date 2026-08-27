# Constantes globales et tables de difficulté du curriculum.
import jax.numpy as jnp

# Dimensions / horizon
GRID = 10            # taille de grille
K_MAX = 15           # nb max de murs possibles (statique pour jit) : 100 * 0.15 = 15
MAX_STEPS = 400      # horizon d'un épisode

# Difficulté de CHAQUE étape du curriculum (index = distance 1..7)
#   étapes 1-4 : navigation + murs croissants, pas de prédateur
#   étape 5    : prédateur STATIQUE (apprendre à le contourner comme un mur
#                dangereux, sans le stress du mouvement)
#   étape 6    : prédateur lent (0.03)
#   étape 7    : prédateur plus rapide (0.07)
STAGE_DENSITY = jnp.array([0.00, 0.00, 0.00, 0.05, 0.10, 0.10, 0.12, 0.15])
STAGE_SPEED   = jnp.array([0.00, 0.00, 0.00, 0.00, 0.00, 0.00, 0.03, 0.07])

# Seuils PAR ÉTAPE (host side, pour le curriculum)
# Les étapes prédateur sont jugées plus strictement que la navigation, et la
# finale est la plus exigeante.
STAGE_THRESHOLD = {1: 0.70, 2: 0.70, 3: 0.70, 4: 0.70, 5: 0.50, 6: 0.50, 7: 0.75}

# Nombre MINIMUM d'updates PPO à effectuer par étape avant d'autoriser
# un changement : les étages difficiles exigent beaucoup plus (la politique
# doit CONVERGER — entropie basse — avant de valider, sinon on valide du hasard).
STAGE_MIN_UPDATES = {1: 40, 2: 40, 3: 60, 4: 60, 5: 100, 6: 150, 7: 400}
