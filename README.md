# Hybrid A* — Planification de Trajectoires pour Véhicules Autonomes

[![Streamlit App](https://static.streamlit.io/badges/streamlit_badge_black_white.svg)](https://hybrid-astar.streamlit.app/)
[![Python](https://img.shields.io/badge/Python-3.11+-3776AB?logo=python&logoColor=white)](https://www.python.org/)
[![uv](https://img.shields.io/badge/Package%20Manager-uv-DE5FE9)](https://github.com/astral-sh/uv)

> **🚀 Démo Interactive en Ligne :** Testez le simulateur Hybrid A\*, les courbes de Reeds-Shepp et le lissage Voronoi/Gradient Conjugué directement dans votre navigateur : **[https://hybrid-astar.streamlit.app/](https://hybrid-astar.streamlit.app/)**

Implémentation complète en Python et étude expérimentale de l'algorithme **Hybrid A\*** proposé par Dolgov et al. (*Practical Search Techniques in Path Planning for Autonomous Driving*, AAAI 2008).

Projet réalisé dans le cadre du **Master Science des Données et Analytique (SDA)** — **Université Cadi Ayyad** (FPS & EST-Safi), module *Introduction to Artificial Intelligence*.

![Simulation Hybrid A* + Reeds-Shepp](results/hybrid_astar_reeds_shepp.gif)

---

## Structure du Projet

```text
hybrid-astar/
├── app.py                         # Application Web interactive (Streamlit)
├── exp1_astar_vs_hybrid.py        # A* Classique (2D) vs Hybrid A* (3D) + modèle 3 cercles
├── exp2_ablation_heuristique.py   # Ablation : Euclidienne vs Holonomic-with-obstacles (Dijkstra 2D)
├── exp3_animation.py              # Simulation cinématique fluide + export GIF
├── exp4_voronoi_smoothing.py      # Champ de potentiel de Voronoi (Éq. 1) + Lissage Gradient Conjugué (CG)
├── exp5_reeds_shepp.py            # Analytic Expansions : Courbes de Reeds-Shepp + GIF convergence exacte
├── rapport/                       # Rapport académique complet en LaTeX (rapport.tex / rapport.pdf)
├── results/                       # Figures PNG, animations GIF et QR Code de la démo
├── NOTES.md                       # Journal d'expérimentation détaillé (v1 à v6)
├── requirements.txt               # Dépendances pour le déploiement Streamlit Cloud
└── pyproject.toml                 # Dépendances gérées par uv
```

---

## Installation et Exécution

### Avec `uv` (Recommandé)

```bash
git clone [https://github.com/Mohammed-Ali-Ineflas/hybrid-astar.git](https://github.com/Mohammed-Ali-Ineflas/hybrid-astar.git)
cd hybrid-astar
uv sync

# Lancer l'application web interactive (Streamlit)
uv run streamlit run app.py

# Ou lancer les 5 expérimentations séparément
uv run exp1_astar_vs_hybrid.py
uv run exp2_ablation_heuristique.py
uv run exp3_animation.py
uv run exp4_voronoi_smoothing.py
uv run exp5_reeds_shepp.py
```

### Avec `pip` / `venv`

```bash
git clone [https://github.com/Mohammed-Ali-Ineflas/hybrid-astar.git](https://github.com/Mohammed-Ali-Ineflas/hybrid-astar.git)
cd hybrid-astar
python -m venv .venv
# Windows : .venv\Scripts\activate  |  Mac/Linux : source .venv/bin/activate
pip install -r requirements.txt

streamlit run app.py
```

---

## Synthèse des Résultats Expérimentaux

| Expérience | Composante évaluée | Résultat Clé |
| :--- | :--- | :--- |
| **Exp. 1** | A\* Classique vs Hybrid A\* (1 vs 3 cercles) | A\* génère des zig-zags non-drivables ; le modèle **3 cercles** réduit l'exploration de **4 000** à **2 288 nœuds (-42,8 %)** avec **0 collision**. |
| **Exp. 2** | Ablation Heuristique | *Holonomic-with-obstacles* (Dijkstra 2D) réduit les nœuds de **3 438** à **3 043 (-11,5 %)** et le temps de **362 ms** à **296 ms (-18,2 %)**. |
| **Exp. 3** | Simulation & Discrétisation | Stationnement réaliste sans collision à `169°` (cible `180°`). L'échec à tolérance `0.08 rad` (< pas `15°`) démontre la nécessité de Reeds-Shepp. |
| **Exp. 4** | Champ de Voronoi + Gradient Conjugué | Convergence en **177 itérations** : courbure moyenne réduite de `0.176` à `0.105 rad/m` (**-40,1 %**), courbure max de `0.358` à `0.294 rad/m`, distance min obstacles augmentée de `1.51 m` à `1.67 m` (**+10,6 %**). |
| **Exp. 5** | Analytic Expansions (Reeds-Shepp) | Exploration réduite de **2 505** à **42 nœuds (-98,3 %)** et temps de **295 ms** à **15 ms (×19,6 plus rapide)** avec convergence exacte (**0,000 m / 0,00°**). |

---

## Auteurs & Encadrement

- **Réalisé par :** Mohammed-Ali Ineflas & Raïhana Bensatra
- **Encadré par :** Pr. Jamal Bakkas (EST-Safi)

## Référence

Dolgov, D., Thrun, S., Montemerlo, M., & Diebel, J. (2008). *Practical Search Techniques in Path Planning for Autonomous Driving*. Proceedings of the AAAI Conference on Artificial Intelligence (AAAI-08).