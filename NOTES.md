# Journal des Expérimentations — Hybrid A* (Dolgov et al., AAAI 2008)

## v1 — Prototype de base (`exp1_astar_vs_hybrid.py`)
- Implémentation de A* Classique (2D) vs Hybrid A* (3D continu : x, y, theta).
- Résultats : A* Classique (104 nœuds, trajectoire en zig-zag non-drivable) vs Hybrid A* (4000 nœuds, manœuvre de créneau réaliste).
- Problème observé : collision légère du coin du véhicule avec le mur du parking (modèle 1 cercle insuffisant).

## v2 — Détection de collision : Modèle 3 cercles
- Remplacement du cercle unique par 3 cercles alignés (arrière, centre, avant).
- Résultat : 0 collision + réduction des nœuds explorés de 4000 à 2288 (-42.8%).

## v3 — Test d'ablation sur l'heuristique (`exp2_ablation_heuristique.py`)
- Comparaison de Hybrid A* avec heuristique Euclidienne seule vs Holonomic-with-obstacles (Dijkstra 2D).
- Euclidienne seule : 3438 nœuds | 362 ms.
- Holonomic-with-obstacles : 3043 nœuds | 296 ms (-11.5% nœuds explorés, -18.2% temps de calcul).

## v4 — Animation, Précision et Limite de Discrétisation (`exp3_animation.py`)
- Ajout d'interpolation fluide, indicateur de sens (avant/arrière) et export GIF dans `results/hybrid_astar_parking.gif`.
- Ajustement du rayon de collision à `1.45m` (marge visuelle complète sur la grille) et suppression du snap latéral artificiel.
- Résultat final : position `(24.9m, 7.3m)` (cible `25.0m, 7.5m`), angle `169°` (cible `180°`), 0 collision.
- **Observation clé :** Une tolérance angulaire trop stricte (`0.08 rad` ≈ 4.5°) échoue car elle est inférieure au pas de discrétisation angulaire (`15°`). Cela justifie concrètement l'utilisation des *Analytic Expansions* (courbes de Reeds-Shepp) dans le papier original.