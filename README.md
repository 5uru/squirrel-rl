# squirrel-rl

Apprentissage par renforcement d'un petit agent (un « écureuil ») qui doit rejoindre une noix
sur une grille `10×10`, en évitant des murs et un prédateur. Le tout en **PPO vectorisé (JAX)**,
avec un **curriculum learning** en 7 étapes de difficulté croissante.

> **Résultat** : taux de succès greedy de **1.00 / 1.00 / 1.00 / 1.00 / 0.97 / 0.98 / 0.92**
> sur les niveaux D1 à D7 (moyenne **0.982** ; meilleur modèle **0.989**).

---

## 📄 Documentation / papiers

Deux versions d'un papier décrivant le projet sont fournies, avec un ton naturel
(projet d'apprentissage) :

| Langue | PDF                                     |
|---|-----------------------------------------|
| Français | [`Report_PPO.pdf`](Report_PPO.pdf)       |
| English | [`Report_PPO_en.pdf`](Report_PPO_en.pdf) |


Les papiers citent trois références :

1. Schulman et al., *Proximal Policy Optimization Algorithms* — [arXiv:1707.06347](https://arxiv.org/abs/1707.06347)
2. Schulman et al., *High-Dimensional Continuous Control Using Generalized Advantage Estimation* — [arXiv:1506.02438](https://arxiv.org/abs/1506.02438)
3. Narvekar et al., *Curriculum Learning for Reinforcement Learning Domains: A Framework and Survey* — [arXiv:2003.04960](https://arxiv.org/abs/2003.04960)

---

## 🐿️ Le problème

- **Grille** `10×10` où un écureuil (`S`) doit atteindre une noix (`N`).
- La noix est placée à une distance de Manhattan **exactement `d`** du départ (`d` = étape, 1 à 7).
- **Murs** (`#`) : densité croissante avec `d` (0 % à 15 %), toujours *hors* du chemin de solution.
- **Prédateur** (`P`) : présent dès l'étape 5 ; d'abord statique, puis de plus en plus rapide.
- **Fin d'épisode** : noix atteinte (succès), capturé (échec), ou timeout après 400 pas (échec).
- **Actions** : 4 déplacements cardinaux ; un déplacement vers un mur ou hors grille est annulé.

---

## 🧱 Structure du code

Le code final est un package modulaire `squirrel_ppo/` :

| Module | Rôle |
|---|---|
| `config.py` | Constantes + tables des 7 étapes (densité / vitesse / seuil / min-updates) |
| `env.py` | État, génération (`_reset_one`), observation, `step_core`, helpers PRNG |
| `networks.py` | `Actor`, `Critic`, `PPOTrainState`, `create_ppo_train_state` |
| `ppo.py` | `compute_gae_v`, `ppo_loss`, `update_ppo` |
| `curriculum.py` | `VectorizedCurriculum` (avancement greedy) |
| `rollout.py` | `collect_rollout_v` (auto-reset, suivi curriculum) |
| `evaluate.py` | `evaluate_v` (retour détaillé succès / capturé / timeout) |
| `train.py` | Boucle d'entraînement + CLI + écriture `eval_history.csv` |
| `__init__.py` | Export public (`import squirrel_ppo as m`) |

Scripts d'accompagnement :

| Fichier | Rôle |
|---|---|
| `demo_ppo.py` | Démo texte (ASCII) |
| `demo_pygame.py` | Démo interactive Pygame (rendu graphique) |

---

## ⚙️ Installation

Python ≥ 3.11 recommandé. Créer un environnement virtuel puis installer les dépendances :

```bash
python -m venv .venv
source .venv/bin/activate          # Windows : .venv\Scripts\activate
pip install -r requirements.txt
```

> **Sur GPU AMD (ROCm / MI300X)** : remplacer la ligne `jax` par `jax[rocm]` dans `requirements.txt`
> avant l'installation, puis `pip install "jax[rocm]"`.

---

## 🚀 Entraînement

Depuis la racine du projet :

```bash
python -m squirrel_ppo.train \
    --num-envs 128 --num-steps 128 --total-timesteps 30000000 \
    --batch-size 1024 --num-epochs 4 --window 200
```

Options principales : `--num-envs`, `--num-steps`, `--batch-size`, `--num-epochs`, `--lr`,
`--seed`, `--eval-interval`, `--init-params` (reprise), `--start-level` (forcer l'étape de départ).

**Sorties produites** :

| Fichier | Contenu |
|---|---|
| `model/ppo_params.pkl` | Modèle final |
| `model/ppo_params_best.pkl` | Meilleur modèle (greedy réel) |
| `model/ppo_checkpoint.pkl` | Checkpoint périodique (toutes les 50 updates) |
| `eval_history.csv` | Journal structuré des évaluations |
| `learning_curves_ppo.png` | Courbes d'apprentissage |

---

## 🎮 Démo et visualisation

```bash
# Démo interactive Pygame (rejoue les 7 étapes)
python demo_pygame.py --params model/ppo_params_best.pkl
```

---

## 📈 Résultats

Évaluation greedy réelle (murs + prédateur) au dernier point d'entraînement :

| Niveau | Succès | Capturé | Timeout |
|---|---|---|---|
| D1 | 1.00 | 0 % | 0 % |
| D2 | 1.00 | 0 % | 0 % |
| D3 | 1.00 | 0 % | 0 % |
| D4 | 1.00 | 0 % | 0 % |
| D5 | 0.97 | 0 % | 3.1 % |
| D6 | 0.98 | 1.6 % | 0 % |
| D7 | **0.92** | 4.7 % | 3.1 % |

Meilleur modèle global : **0.989** de moyenne (update 525).

---

## 🔑 Idées clés du projet

1. **Génération toujours solvable** : un « chemin en L » est préservé des murs, et le prédateur est
   placé hors du chemin direct, à distance de sécurité.
2. **Récompense unilatérale** : on récompense le rapprochement, sans jamais punir l'éloignement ;
   chaque mauvais comportement (mur, oscillation, retour en arrière) reçoit une pénalité distincte.
3. **Curriculum greedy** : l'avancement est piloté par la politique *déterministe*, pas par
   l'exploration (qui « réussit par chance »).
4. **Vectorisation totale** en JAX (`jax.vmap`) : 128 environnements en parallèle sur GPU.
