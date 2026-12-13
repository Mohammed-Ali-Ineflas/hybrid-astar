# Journal des Expérimentations — Hybrid A*

## v1 — Prototype de base
- Implémentation A* Classique (104 nœuds) vs Hybrid A* (4000 nœuds).
- Problème observé : collision légère du coin du véhicule dans le parking (modèle 1 cercle insuffisant).

## v2 — Amélioration détection de collision (Modèle 3 cercles)
- Remplacement du cercle unique par 3 cercles (arrière, centre, avant, rayon 1.05m).
- Résultat : 0 collision + réduction des nœuds explorés de 4000 à 2288 (-42.8%).

## v3 — Test d'ablation sur l'heuristique
- Euclidienne seule : 3438 nœuds | 362 ms.
- Holonomic-with-obstacles (Dijkstra 2D) : 3043 nœuds | 296 ms (-11.5% nœuds).

## v4 — Animation & Précision finale
- Ajout d'interpolation fluide + export GIF.
- Correction de la tolérance d'arrivée (< 1.0m, < 0.25 rad) + snap final pour garer le véhicule au centre exact.