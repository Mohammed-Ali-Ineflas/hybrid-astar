import heapq
import math
import os
import matplotlib.pyplot as plt
import numpy as np
from scipy.ndimage import distance_transform_edt, map_coordinates
from scipy.optimize import minimize

# ==========================================
# 1. PARAMÈTRES (IDENTIQUES À EXP3)
# ==========================================
MAP_W, MAP_H = 30, 20
XY_RES = 1.0
THETA_RES = np.deg2rad(15)
N_THETA = int(2 * np.pi / THETA_RES)

WHEELBASE = 2.5
MAX_STEER = 0.6
STEP_SIZE = 1.2
K_MAX = math.tan(MAX_STEER) / WHEELBASE  # Courbure maximale du véhicule

REV_PENALTY = 2.0
SWITCH_PENALTY = 5.0
STEER_PENALTY = 0.2


def normalize_angle(angle):
  return (angle + np.pi) % (2 * np.pi) - np.pi


def create_map():
  grid = np.zeros((MAP_W, MAP_H), dtype=int)
  grid[0, :] = 1
  grid[-1, :] = 1
  grid[:, 0] = 1
  grid[:, -1] = 1
  grid[10:12, 4:15] = 1
  grid[12:18, 13:15] = 1
  grid[22:28, 3:5] = 1
  grid[22:28, 10:12] = 1
  return grid


def is_collision(x, y, theta, grid):
  offsets = [-1.2, 0.0, 1.2]
  radius = 1.45
  for off in offsets:
    cx = x + off * math.cos(theta)
    cy = y + off * math.sin(theta)
    ix, iy = int(round(cx)), int(round(cy))
    if ix < 1 or ix >= MAP_W - 1 or iy < 1 or iy >= MAP_H - 1:
      return True
    for dx in [-2, -1, 0, 1, 2]:
      for dy in [-2, -1, 0, 1, 2]:
        nx, ny = ix + dx, iy + dy
        if 0 <= nx < MAP_W and 0 <= ny < MAP_H:
          if grid[nx, ny] == 1 and math.hypot(cx - nx, cy - ny) < radius:
            return True
  return False


# ==========================================
# 2. CHAMP DE POTENTIEL DE VORONOI — ÉQ. (1)
# ==========================================
def compute_voronoi_field(grid, alpha=2.0, d_o_max=6.0):
  """
  Implémentation exacte de l'Équation (1) de Dolgov et al. (AAAI 2008) :
  rho_V(x,y) = (alpha / (alpha + d_O)) * (d_V / (d_O + d_V)) * ((d_O - d_max)^2 / d_max^2)
  """
  free = grid == 0
  # d_O : distance euclidienne à l'obstacle le plus proche + coordonnées de cet obstacle
  res_edt = distance_transform_edt(free, return_indices=True)
  assert isinstance(res_edt, tuple)
  d_obs, indices = res_edt

  # Extraction du Diagramme de Voronoi Généralisé (GVD / crêtes entre obstacles distincts)
  gvd = np.zeros_like(grid, dtype=bool)
  for x in range(1, MAP_W - 1):
    for y in range(1, MAP_H - 1):
      if not free[x, y]:
        continue
      ox, oy = indices[0, x, y], indices[1, x, y]
      for dx, dy in [(1, 0), (-1, 0), (0, 1), (0, -1)]:
        nx, ny = x + dx, y + dy
        if free[nx, ny]:
          nox, noy = indices[0, nx, ny], indices[1, nx, ny]
          # Si deux voisins libres ont des obstacles les plus proches distants -> crête GVD
          if math.hypot(ox - nox, oy - noy) >= 3.0:
            gvd[x, y] = True
            break

  # d_V : distance euclidienne à la crête de Voronoi la plus proche
  d_vor = distance_transform_edt(~gvd)
  assert isinstance(d_vor, np.ndarray)

  # Calcul de rho_V(x, y) ∈ [0, 1]
  rho_v = np.zeros_like(d_obs, dtype=float)
  mask = free & (d_obs <= d_o_max)
  denom = d_obs[mask] + d_vor[mask]
  vor_factor = np.where(denom > 1e-6, d_vor[mask] / denom, 0.0)

  rho_v[mask] = (
      (alpha / (alpha + d_obs[mask]))
      * vor_factor
      * (((d_obs[mask] - d_o_max) ** 2) / (d_o_max**2))
  )
  return rho_v, d_obs, gvd


# ==========================================
# 3. HYBRID A* (TRAJECTOIRE BRUTE)
# ==========================================
def compute_holonomic_heuristic(goal_xy, grid):
  gx, gy = int(round(goal_xy[0])), int(round(goal_xy[1]))
  dist = np.full((MAP_W, MAP_H), np.inf)
  dist[gx, gy] = 0.0
  pq = [(0.0, gx, gy)]
  moves = [
      (1, 0, 1.0),
      (-1, 0, 1.0),
      (0, 1, 1.0),
      (0, -1, 1.0),
      (1, 1, 1.414),
      (1, -1, 1.414),
      (-1, 1, 1.414),
      (-1, -1, 1.414),
  ]
  while pq:
    d, x, y = heapq.heappop(pq)
    if d > dist[x, y]:
      continue
    for dx, dy, cost in moves:
      nx, ny = x + dx, y + dy
      if 0 <= nx < MAP_W and 0 <= ny < MAP_H and grid[nx, ny] == 0:
        nd = d + cost
        if nd < dist[nx, ny]:
          dist[nx, ny] = nd
          heapq.heappush(pq, (nd, nx, ny))
  return dist


def hybrid_astar(start, goal, grid, holo_h):
  sx, sy, stheta = start
  gx, gy, gtheta = goal

  def discretize(x, y, theta):
    return (
        int(x / XY_RES),
        int(y / XY_RES),
        int((normalize_angle(theta) + np.pi) / THETA_RES) % N_THETA,
    )

  def heuristic(x, y):
    ix = min(max(int(round(x)), 0), MAP_W - 1)
    iy = min(max(int(round(y)), 0), MAP_H - 1)
    return max(holo_h[ix, iy], math.hypot(x - gx, y - gy))

  start_key = discretize(sx, sy, stheta)
  pq = [(heuristic(sx, sy), 0.0, sx, sy, stheta, 1, 0.0)]
  best_g = {start_key: 0.0}
  came_from = {}
  steers = [-MAX_STEER, 0.0, MAX_STEER]
  directions = [1, -1]

  while pq:
    _, g, x, y, theta, prev_dir, prev_steer = heapq.heappop(pq)
    if (
        abs(x - gx) < 0.8
        and abs(y - gy) < 0.4
        and abs(normalize_angle(theta - gtheta)) < 0.20
    ):
      path = [(x, y, theta)]
      curr_key = discretize(x, y, theta)
      while curr_key in came_from:
        prev_key, px, py, ptheta = came_from[curr_key]
        path.append((px, py, ptheta))
        curr_key = prev_key
      return path[::-1]

    curr_key = discretize(x, y, theta)
    for d in directions:
      for steer in steers:
        nx = x + d * STEP_SIZE * math.cos(theta)
        ny = y + d * STEP_SIZE * math.sin(theta)
        ntheta = normalize_angle(
            theta + (d * STEP_SIZE / WHEELBASE) * math.tan(steer)
        )
        if is_collision(nx, ny, ntheta, grid):
          continue
        nkey = discretize(nx, ny, ntheta)
        step_cost = STEP_SIZE * (REV_PENALTY if d == -1 else 1.0)
        if d != prev_dir:
          step_cost += SWITCH_PENALTY
        step_cost += STEER_PENALTY * abs(steer - prev_steer)
        ng = g + step_cost
        if ng < best_g.get(nkey, np.inf):
          best_g[nkey] = ng
          came_from[nkey] = (curr_key, x, y, theta)
          heapq.heappush(
              pq, (ng + heuristic(nx, ny), ng, nx, ny, ntheta, d, steer)
          )
  return None


# ==========================================
# 4. LISSAGE PAR GRADIENT CONJUGUÉ (CG)
# ==========================================
def detect_cusps(pts):
  """Détecte les points de rebroussement (changement avant <-> arrière) à garder fixes."""
  fixed = {0, len(pts) - 1}
  for i in range(1, len(pts) - 1):
    v1 = pts[i] - pts[i - 1]
    v2 = pts[i + 1] - pts[i]
    if np.dot(v1, v2) < 0:
      fixed.add(i)
  return fixed


def compute_curvatures(pts, fixed_indices):
  curvatures = []
  for i in range(1, len(pts) - 1):
    if i in fixed_indices:
      continue
    v1 = pts[i] - pts[i - 1]
    v2 = pts[i + 1] - pts[i]
    n1, n2 = np.linalg.norm(v1), np.linalg.norm(v2)
    if n1 > 1e-6 and n2 > 1e-6:
      cos_phi = np.clip(np.dot(v1, v2) / (n1 * n2), -1.0, 1.0)
      dphi = math.acos(cos_phi)
      curvatures.append(dphi / n1)
  return np.array(curvatures)


def smooth_path_cg(
    raw_path, rho_v, d_obs, w_rho=2.0, w_obs=5.0, w_k=10.0, w_s=4.0, d_safe=2.0
):
  """
  Minimisation de la fonction objectif J de Dolgov et al. (2008)
  par la méthode du Gradient Conjugué (CG).
  """
  pts0 = np.array([[p[0], p[1]] for p in raw_path], dtype=float)
  fixed = detect_cusps(pts0)
  free_idx = [i for i in range(len(pts0)) if i not in fixed]

  def objective(flat_free):
    pts = pts0.copy()
    pts[free_idx] = flat_free.reshape(-1, 2)

    xs, ys = pts[:, 0], pts[:, 1]
    # Interpolation bilinéaire continue des champs rho_V et d_O
    rho_vals = map_coordinates(rho_v, [xs, ys], order=1, mode="nearest")
    obs_vals = map_coordinates(d_obs, [xs, ys], order=1, mode="nearest")

    # 1. Terme Voronoi (centrage dans les couloirs)
    j_vor = w_rho * np.sum(rho_vals)

    # 2. Terme Pénalité Obstacle (si distance < d_safe)
    obs_pen = np.maximum(0.0, d_safe - obs_vals)
    j_obs = w_obs * np.sum(obs_pen**2)

    # 3. Terme Lissage (Smoothness) & 4. Terme Courbure Max
    j_smooth = 0.0
    j_curv = 0.0
    for i in range(1, len(pts) - 1):
      if i in fixed:
        continue
      v1 = pts[i] - pts[i - 1]
      v2 = pts[i + 1] - pts[i]
      j_smooth += np.sum((v2 - v1) ** 2)

      n1, n2 = np.linalg.norm(v1), np.linalg.norm(v2)
      if n1 > 1e-6 and n2 > 1e-6:
        cos_phi = np.clip(np.dot(v1, v2) / (n1 * n2), -1.0, 1.0)
        dphi = math.acos(cos_phi)
        kappa = dphi / n1
        if kappa > K_MAX:
          j_curv += (kappa - K_MAX) ** 2

    return j_vor + j_obs + w_s * j_smooth + w_k * j_curv

  x0 = pts0[free_idx].flatten()
  res = minimize(
      objective, x0, method="CG", options={"maxiter": 200, "gtol": 1e-3}
  )

  smoothed = pts0.copy()
  smoothed[free_idx] = res.x.reshape(-1, 2)
  return smoothed, fixed, res


# ==========================================
# 5. EXÉCUTION ET VISUALISATION (FIG 5 & 7)
# ==========================================
if __name__ == "__main__":
  grid = create_map()
  start = (4.0, 4.0, 0.0)
  goal = (25.0, 7.5, np.pi)

  print("1/3 - Calcul du Champ de Potentiel de Voronoi (Éq. 1)...")
  rho_v, d_obs, gvd = compute_voronoi_field(grid)

  print("2/3 - Recherche Hybrid A* (trajectoire brute)...")
  holo_h = compute_holonomic_heuristic((goal[0], goal[1]), grid)
  raw_path = hybrid_astar(start, goal, grid, holo_h)
  if raw_path is None:
    raise RuntimeError("Aucun chemin trouvé !")
  raw_pts = np.array([[p[0], p[1]] for p in raw_path])

  print("3/3 - Lissage par Gradient Conjugué (CG)...")
  smooth_pts, fixed, res = smooth_path_cg(raw_path, rho_v, d_obs)

  # Métriques comparatives (Avant vs Après lissage)
  curv_raw = compute_curvatures(raw_pts, fixed)
  curv_smooth = compute_curvatures(smooth_pts, fixed)
  obs_raw = map_coordinates(
      d_obs, [raw_pts[:, 0], raw_pts[:, 1]], order=1, mode="nearest"
  )
  obs_smooth = map_coordinates(
      d_obs, [smooth_pts[:, 0], smooth_pts[:, 1]], order=1, mode="nearest"
  )

  print("\n--- RÉSULTATS DU LISSAGE (GRADIENT CONJUGUÉ) ---")
  print(f"Convergence CG : {res.nit} itérations")
  print(
      f"Courbure moyenne : {curv_raw.mean():.3f} -> {curv_smooth.mean():.3f}"
      f" rad/m ({(1 - curv_smooth.mean()/curv_raw.mean())*100:+.1f}%)"
  )
  print(
      f"Courbure max     : {curv_raw.max():.3f} -> {curv_smooth.max():.3f}"
      f" rad/m (limite K_max = {K_MAX:.3f})"
  )
  print(
      f"Distance min obs : {obs_raw.min():.2f} m -> {obs_smooth.min():.2f} m"
  )

  # Affichage côte à côte (Gauche : Champ de Voronoi | Droite : Avant vs Après Lissage)
  fig, axes = plt.subplots(1, 2, figsize=(15, 6))

  # Sous-figure 1 : Champ de Voronoi (style Figure 5 du papier)
  im = axes[0].imshow(rho_v.T, origin="lower", cmap="inferno", vmin=0, vmax=1)
  axes[0].imshow(
      np.ma.masked_where(grid.T == 0, grid.T),
      origin="lower",
      cmap="Greys",
      vmin=0,
      vmax=1.2,
  )
  gy, gx = np.where(gvd.T)
  axes[0].scatter(
      gx, gy, s=8, c="cyan", alpha=0.7, label="Crêtes de Voronoi (GVD)"
  )
  axes[0].set_title(r"Champ de Potentiel de Voronoi $\rho_V(x,y)$ (Éq. 1)")
  axes[0].set_xlabel("X (mètres)")
  axes[0].set_ylabel("Y (mètres)")
  axes[0].legend(loc="upper right")
  plt.colorbar(im, ax=axes[0], fraction=0.046, pad=0.04, label=r"$\rho_V$")

  # Sous-figure 2 : Avant vs Après Lissage (style Figure 7 du papier)
  axes[1].imshow(grid.T, origin="lower", cmap="Greys", alpha=0.85)
  axes[1].plot(
      raw_pts[:, 0],
      raw_pts[:, 1],
      "r--",
      linewidth=2.0,
      alpha=0.8,
      label=f"Hybrid A* brut (courbure moy. {curv_raw.mean():.3f})",
  )
  axes[1].plot(
      smooth_pts[:, 0],
      smooth_pts[:, 1],
      "b-",
      linewidth=2.8,
      label=f"Après Gradient Conjugué (courbure moy. {curv_smooth.mean():.3f})",
  )
  cusps = [i for i in fixed if i not in (0, len(raw_pts) - 1)]
  if cusps:
    axes[1].scatter(
        smooth_pts[cusps, 0],
        smooth_pts[cusps, 1],
        c="orange",
        s=70,
        zorder=5,
        edgecolor="black",
        label="Point de rebroussement (Marche arrière)",
    )
  axes[1].set_title(
      "Lissage par Gradient Conjugué (Avant vs Après optimisation)"
  )
  axes[1].set_xlabel("X (mètres)")
  axes[1].set_ylabel("Y (mètres)")
  axes[1].legend(loc="upper right")
  axes[1].grid(True, alpha=0.25)

  plt.tight_layout()
  os.makedirs("results", exist_ok=True)
  out_path = os.path.join("results", "figure4.png")
  plt.savefig(out_path, dpi=200)
  print(f"Figure sauvegardée dans : {out_path}")
  plt.show()