# Hybrid A* — Planification de Trajectoire pour Véhicules Autonomes

Implémentation en Python et étude expérimentale de l'algorithme **Hybrid A\*** proposé par Dolgov et al. (*Practical Search Techniques in Path Planning for Autonomous Driving*, AAAI 2008).

![Simulation Hybrid A*](results/hybrid_astar_parking.gif)

## Structure du Projet

- `exp1_astar_vs_hybrid.py` : Comparaison entre **A\* Classique (2D)** et **Hybrid A\* (3D continu : $x, y, \theta$)** sur un scénario de stationnement.
- `exp2_ablation_heuristique.py` : Étude d'ablation comparant l'heuristique **Euclidienne** seule face à l'heuristique **Holonomic-with-obstacles (Dijkstra 2D)**.
- `exp3_animation.py` : Simulation cinématique complète (modèle bicyclette + détection de collision à 3 cercles) avec export GIF.
- `results/` : Figures et animations générées pour le rapport et la présentation.
- `NOTES.md` : Journal d'expérimentation et analyse des résultats.

## Installation et Exécution

### Avec `uv` 
```bash
git clone [https://github.com/Mohammed-Ali-Ineflas/hybrid-astar.git](https://github.com/Mohammed-Ali-Ineflas/hybrid-astar.git)
cd hybrid-astar
uv sync

# Lancer les expérimentations
uv run exp1_astar_vs_hybrid.py
uv run exp2_ablation_heuristique.py
uv run exp3_animation.py