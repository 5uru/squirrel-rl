# Curriculum à étapes : décide le niveau par environnement, mesure le succès
# et pilote l'avancement/le recul. Logique HÔTE (hors JAX, sauf échantillonnage).

import numpy as np
import jax.numpy as jnp

from .config import STAGE_THRESHOLD, STAGE_MIN_UPDATES


class VectorizedCurriculum:
    def __init__(self, min_val=1, max_val=7, window=40, success_threshold=0.4,
                 consecutive_to_advance=2, regress_threshold=0.15,
                 min_episodes=80, min_updates_per_level=20, lower_replay_prob=0.25,
                 log_every=20):
        self.min_val = min_val
        self.max_val = max_val
        self.window = window
        self.success_threshold = success_threshold
        self.consecutive_to_advance = consecutive_to_advance
        self.regress_threshold = regress_threshold
        self.min_episodes = min_episodes
        self.min_updates_per_level = min_updates_per_level
        self.lower_replay_prob = lower_replay_prob
        self.log_every = log_every

        self.current_value = min_val
        self.history = []
        self.episodes_at_level = 0
        self.updates_at_level = 0
        self.consecutive_greedy = 0      # nb d'évals GREEDY consécutives au-dessus du seuil
        self._last_log = -999

    def sample_levels(self, n_envs):
        """Niveaux à attribuer aux n_envs environnement (dont reprise anti-oubli)."""
        levels = np.full(n_envs, self.current_value, dtype=np.int32)
        if self.current_value > self.min_val:
            replay = np.random.uniform(size=n_envs) < self.lower_replay_prob
            idx = np.where(replay)[0]
            if len(idx):
                levels[idx] = np.random.randint(self.min_val, self.current_value, size=len(idx))
        return jnp.asarray(levels)

    def _stage_threshold(self):
        return STAGE_THRESHOLD.get(self.current_value, self.success_threshold)

    def _stage_min_updates(self):
        return STAGE_MIN_UPDATES.get(self.current_value, self.min_updates_per_level)

    @property
    def threshold(self):
        return self._stage_threshold()

    @property
    def min_updates(self):
        return self._stage_min_updates()

    def record(self, success, on_level=True):
        """À appeler pour CHAQUE épisode terminé (succès stochastique 0/1).

        Ne SERT QU'À L'OBSERVATION (log). La décision d'avancer/reculer se fait
        via `greedy_result`/`should_advance`/`should_regress` pilotées par
        l'évaluation GREEDY (politique déterministe), pas par le hasard.
        `on_level` = False pour les épisodes de révision (exclus de la mesure).
        """
        if not on_level:
            return
        self.history.append(float(success))
        self.episodes_at_level += 1
        if len(self.history) < self.window:
            return
        rate = float(np.mean(self.history))
        u = self.updates_at_level
        if (u % self.log_every == 0) and u != self._last_log:
            self._last_log = u
            print(f"  [curriculum] dist={self.current_value} | succès stoch.{rate:.2f} "
                  f"(seuil greedy {self.threshold:.2f}) | {self.episodes_at_level} ép.")
        self.history = []

    def greedy_result(self, rate):
        """Enregistre le résultat d'UNE éval greedy réelle sur l'étape courante."""
        self.consecutive_greedy = self.consecutive_greedy + 1 if rate >= self.threshold else 0

    def should_advance(self):
        return (self.consecutive_greedy >= self.consecutive_to_advance
                and self.updates_at_level >= self.min_updates
                and self.current_value < self.max_val)

    def should_regress(self, rate):
        return (rate < self.regress_threshold
                and self.updates_at_level >= self.min_updates
                and self.current_value > self.min_val)

    def advance(self):
        self.current_value += 1
        self.episodes_at_level = 0
        self.consecutive_greedy = 0
        self.updates_at_level = 0
        print(f"⬆️  Étape maîtrisée en GREEDY (seuil {self._stage_threshold():.2f}) "
              f"-> distance {self.current_value}")

    def regress(self):
        self.current_value -= 1
        self.episodes_at_level = 0
        self.consecutive_greedy = 0
        self.updates_at_level = 0
        print(f"⬇️  Étape trop dure en GREEDY -> distance {self.current_value}")

    def on_update(self):
        self.updates_at_level += 1

    def is_mastery_complete(self):
        return (self.current_value >= self.max_val
                and self.consecutive_greedy >= self.consecutive_to_advance)
