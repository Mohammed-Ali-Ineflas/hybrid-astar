# Journal des Expérimentations — Hybrid A* (Dolgov et al., AAAI 2008)

## v1 — Prototype de base (`exp1_astar_vs_hybrid.py`)
- Implémentation de A* Classique (2D) vs Hybrid A* (3D continu : x, y, theta).
- Résultats : A* Classique (104 nœuds, trajectoire en zig-zag non-drivable) vs Hybrid A* (4 000 nœuds, manœuvre de créneau réaliste).
- Problème observé : collision légère du coin du véhicule avec le mur du parking (modèle 1 cercle insuffisant).

## v2 — Détection de collision : Modèle 3 cercles
- Remplacement du cercle unique par 3 cercles alignés (arrière, centre, avant).
- Résultat : 0 collision + réduction des nœuds explorés de 4 000 à 2 288 (**-42,8 %**).

## v3 — Test d'ablation sur l'heuristique (`exp2_ablation_heuristique.py`)
- Comparaison de Hybrid A* avec heuristique Euclidienne seule vs *Holonomic-with-obstacles* (Dijkstra 2D).
- Euclidienne seule : 3 438 nœuds | 362 ms.
- *Holonomic-with-obstacles* : 3 043 nœuds | 296 ms (**-11,5 %** nœuds explorés, **-18,2 %** temps de calcul).

## v4 — Animation, Précision et Limite de Discrétisation (`exp3_animation.py`)
- Ajout d'interpolation fluide, indicateur de sens (avant/arrière) et export GIF dans `results/hybrid_astar_parking.gif`.
- Ajustement du rayon de collision à `1.45 m` (marge visuelle complète sur la grille) et suppression du snap latéral artificiel.
- Résultat : position `(24.9 m, 7.3 m)` (cible `25.0 m, 7.5 m`), angle `169°` (cible `180°`), 0 collision.
- **Observation clé :** Une tolérance angulaire trop stricte (`0.08 rad` ≈ 4,5°) échoue car elle est inférieure au pas de discrétisation angulaire (`15°`), ce qui justifie l'ajout des *Analytic Expansions* (Reeds-Shepp).

## v5 — Champ de Voronoi & Lissage par Gradient Conjugué (`exp4_voronoi_smoothing.py`)
- Implémentation du champ de potentiel de Voronoi $\rho_V(x,y)$ (Éq. 1) avec extraction des crêtes GVD.
- Lissage par Gradient Conjugué (`scipy.optimize.minimize(..., method="CG")`) en gardant le point de rebroussement fixe.
- **Convergence CG :** 177 itérations.
- **Courbure moyenne :** `0.176` → `0.105 rad/m` (**-40,1 %**).
- **Courbure maximale :** `0.358` → `0.294 rad/m` (limite physique $\kappa_{\max} = 0.274\text{ rad/m}$).
- **Distance minimale aux obstacles :** `1.51 m` → `1.67 m` (**+10,6 %** de marge de sécurité).
- Figure sauvegardée : `results/figure4.png`.

## v6 — Analytic Expansions : Courbes de Reeds-Shepp (`exp5_reeds_shepp.py`)
- Implémentation des familles Reeds-Shepp (CSC & CCC) avec vérification de collision (modèle 3 cercles).
- **Sans Reeds-Shepp :** 2 505 nœuds | 233 ms | Pose finale `(24.91, 7.34)` | erreur `0.18 m`, `10.7°`.
- **Avec Reeds-Shepp (`L+R-L-`) :** **42 nœuds (-98,3 %)** | **12 ms (-94,8 %, ×19 plus rapide)** | Pose finale `(25.00, 7.50)` | erreur **`0.000 m`, `0.00°`** (convergence exacte).
- Figure sauvegardée : `results/figure_5.png`.