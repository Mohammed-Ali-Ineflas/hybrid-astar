import heapq
import math
import time
import matplotlib.patches as patches
import matplotlib.pyplot as plt
import numpy as np

# ==========================================
# 1. PARAMÈTRES DU VÉHICULE ET DE LA GRILLE
# ==========================================
MAP_W, MAP_H = 30, 20  # Taille de la carte (en mètres)
XY_RES = 1.0  # Résolution grille (x, y)
THETA_RES = np.deg2rad(15)  # Résolution angulaire (15 degrés)
N_THETA = int(2 * np.pi / THETA_RES)

WHEELBASE = 2.5  # Empattement de la voiture (L)
CAR_LEN = 3.6  # Longueur voiture (pour l'affichage)
CAR_WID = 1.8  # Largeur voiture
MAX_STEER = 0.6  # Angle de braquage max (rad ~34°)
STEP_SIZE = 1.2  # Distance par pas (> XY_RES pour changer de cellule)

# Pénalités (comme dans le papier Dolgov et al. 2008)
REV_PENALTY = 2.0  # Pénalité marche arrière
SWITCH_PENALTY = 5.0  # Pénalité changement de direction (avant <-> arrière)
STEER_PENALTY = 0.2  # Pénalité changement d'angle de volant


def normalize_angle(angle):
  return (angle + np.pi) % (2 * np.pi) - np.pi


# ==========================================
# 2. CRÉATION DE LA CARTE (SCÉNARIO PARKING)
# ==========================================
def create_map():
  grid = np.zeros((MAP_W, MAP_H), dtype=int)
  # Bordures
  grid[0, :] = 1
  grid[-1, :] = 1
  grid[:, 0] = 1
  grid[:, -1] = 1

  # Obstacle en U (mur au milieu pour tester l'heuristique)
  grid[10:12, 4:15] = 1
  grid[12:18, 13:15] = 1

  # Place de parking à droite (entre y=4 et y=10)
  grid[22:28, 3:5] = 1  # Mur bas du parking
  grid[22:28, 10:12] = 1  # Mur haut du parking
  return grid


def is_collision(x, y, theta, grid):
  # 3 cercles le long de la voiture (arrière, centre, avant)
  offsets = [-1.1, 0.0, 1.1]
  radius = 1.05  # Couvre la largeur (1.8m) + petite marge de sécurité

  for off in offsets:
    cx = x + off * math.cos(theta)
    cy = y + off * math.sin(theta)
    ix, iy = int(round(cx)), int(round(cy))

    # Vérification des bordures
    if ix < 1 or ix >= MAP_W - 1 or iy < 1 or iy >= MAP_H - 1:
      return True

    # Vérification des obstacles autour de chaque cercle
    for dx in [-2, -1, 0, 1, 2]:
      for dy in [-2, -1, 0, 1, 2]:
        nx, ny = ix + dx, iy + dy
        if 0 <= nx < MAP_W and 0 <= ny < MAP_H:
          if grid[nx, ny] == 1 and math.hypot(cx - nx, cy - ny) < radius:
            return True
  return False

# ==========================================
# 3. HEURISTIQUE HOLONOMIC-WITH-OBSTACLES (DIJKSTRA 2D)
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


# ==========================================
# 4. A* CLASSIQUE 2D (BASELINE)
# ==========================================
def classic_astar(start, goal, grid):
  t0 = time.time()
  sx, sy = int(round(start[0])), int(round(start[1]))
  gx, gy = int(round(goal[0])), int(round(goal[1]))

  pq = [(0.0, 0.0, sx, sy)]
  came_from = {}
  g_score = {(sx, sy): 0.0}
  nodes_expanded = 0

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
    _, g, x, y = heapq.heappop(pq)
    nodes_expanded += 1

    if (x, y) == (gx, gy):
      path = []
      curr = (x, y)
      while curr in came_from:
        path.append(curr)
        curr = came_from[curr]
      path.append((sx, sy))
      return path[::-1], nodes_expanded, time.time() - t0

    for dx, dy, cost in moves:
      nx, ny = x + dx, y + dy
      if 0 <= nx < MAP_W and 0 <= ny < MAP_H and grid[nx, ny] == 0:
        ng = g + cost
        if ng < g_score.get((nx, ny), np.inf):
          g_score[(nx, ny)] = ng
          h = math.hypot(nx - gx, ny - gy)
          came_from[(nx, ny)] = (x, y)
          heapq.heappush(pq, (ng + h, ng, nx, ny))

  return None, nodes_expanded, time.time() - t0


# ==========================================
# 5. HYBRID A* (3D CONTINU + MODÈLE BICYCLETTE)
# ==========================================
def hybrid_astar(start, goal, grid, holo_h):
  t0 = time.time()
  sx, sy, stheta = start
  gx, gy, gtheta = goal

  def discretize(x, y, theta):
    ix = int(x / XY_RES)
    iy = int(y / XY_RES)
    it = int((normalize_angle(theta) + np.pi) / THETA_RES) % N_THETA
    return (ix, iy, it)

  def heuristic(x, y, theta):
    ix = min(max(int(round(x)), 0), MAP_W - 1)
    iy = min(max(int(round(y)), 0), MAP_H - 1)
    h_obs = holo_h[ix, iy]
    h_euc = math.hypot(x - gx, y - gy)
    return max(h_obs, h_euc)

  start_key = discretize(sx, sy, stheta)
  # (f, g, x, y, theta, direction, steer)
  pq = [(heuristic(sx, sy, stheta), 0.0, sx, sy, stheta, 1, 0.0)]
  best_g = {start_key: 0.0}
  came_from = {}
  nodes_expanded = 0

  steers = [-MAX_STEER, 0.0, MAX_STEER]
  directions = [1, -1]  # 1 = Avant, -1 = Arrière

  while pq:
    _, g, x, y, theta, prev_dir, prev_steer = heapq.heappop(pq)
    nodes_expanded += 1

    # Condition d'arrivée (position + orientation)
    if (
        math.hypot(x - gx, y - gy) < 1.5
        and abs(normalize_angle(theta - gtheta)) < 0.45
    ):
      path = [(x, y, theta)]
      curr_key = discretize(x, y, theta)
      while curr_key in came_from:
        prev_key, px, py, ptheta = came_from[curr_key]
        path.append((px, py, ptheta))
        curr_key = prev_key
      return path[::-1], nodes_expanded, time.time() - t0

    curr_key = discretize(x, y, theta)

    for d in directions:
      for steer in steers:
        # Modèle cinématique (Bicycle Model)
        nx = x + d * STEP_SIZE * math.cos(theta)
        ny = y + d * STEP_SIZE * math.sin(theta)
        ntheta = normalize_angle(
            theta + (d * STEP_SIZE / WHEELBASE) * math.tan(steer)
        )

        if is_collision(nx, ny, ntheta, grid):
                  continue

        nkey = discretize(nx, ny, ntheta)
        # Calcul du coût g avec pénalités
        step_cost = STEP_SIZE * (REV_PENALTY if d == -1 else 1.0)
        if d != prev_dir:
          step_cost += SWITCH_PENALTY
        step_cost += STEER_PENALTY * abs(steer - prev_steer)

        ng = g + step_cost
        if ng < best_g.get(nkey, np.inf):
          best_g[nkey] = ng
          f = ng + heuristic(nx, ny, ntheta)
          came_from[nkey] = (curr_key, x, y, theta)
          heapq.heappush(pq, (f, ng, nx, ny, ntheta, d, steer))

  return None, nodes_expanded, time.time() - t0


# ==========================================
# 6. VISUALISATION ET COMPARAISON
# ==========================================
def draw_car(ax, x, y, theta, color="blue", alpha=0.3):
  # Dessine le rectangle de la voiture orienté selon theta
  corners = np.array([
      [-CAR_LEN / 2, -CAR_WID / 2],
      [CAR_LEN / 2, -CAR_WID / 2],
      [CAR_LEN / 2, CAR_WID / 2],
      [-CAR_LEN / 2, CAR_WID / 2],
  ])
  rot = np.array(
      [[math.cos(theta), -math.sin(theta)], [math.sin(theta), math.cos(theta)]]
  )
  rotated = corners @ rot.T + np.array([x, y])
  poly = patches.Polygon(
      rotated, closed=True, edgecolor=color, facecolor=color, alpha=alpha
  )
  ax.add_patch(poly)


if __name__ == "__main__":
  grid = create_map()
  start = (4.0, 4.0, 0.0)  # (x, y, angle=0°)
  goal = (25.0, 7.5, np.pi)  # Garée en marche arrière (angle=180°)

  print("Calcul de l'heuristique 2D (Dijkstra)...")
  holo_h = compute_holonomic_heuristic((goal[0], goal[1]), grid)

  print("Exécution A* Classique...")
  path_a, nodes_a, time_a = classic_astar(start, goal, grid)

  print("Exécution Hybrid A*...")
  path_h, nodes_h, time_h = hybrid_astar(start, goal, grid, holo_h)

  print("\n--- RÉSULTATS COMPARATIFS ---")
  print(
      f"A* Classique : {nodes_a} nœuds | {time_a*1000:.1f} ms | Non-drivable"
      " (zig-zag)"
  )
  print(
      f"Hybrid A*    : {nodes_h} nœuds | {time_h*1000:.1f} ms | Drivable"
      " (cinématique OK)"
  )

  # Affichage
  fig, ax = plt.subplots(figsize=(11, 7))
  ax.imshow(grid.T, origin="lower", cmap="Greys", alpha=0.8)

  if path_a:
    pa = np.array(path_a)
    ax.plot(
        pa[:, 0],
        pa[:, 1],
        "r--",
        linewidth=2,
        label=f"A* Classique ({nodes_a} nœuds)",
    )

  if path_h:
    ph = np.array(path_h)
    ax.plot(
        ph[:, 0],
        ph[:, 1],
        "b-",
        linewidth=2.5,
        label=f"Hybrid A* ({nodes_h} nœuds)",
    )
    for x, y, th in path_h[::2]:  # Afficher la voiture tous les 2 pas
      draw_car(ax, x, y, th, color="blue", alpha=0.15)

  draw_car(ax, start[0], start[1], start[2], color="green", alpha=0.6)
  draw_car(ax, goal[0], goal[1], goal[2], color="orange", alpha=0.6)

  ax.set_title("Comparaison : A* Classique vs Hybrid A* (Dolgov et al., 2008)")
  ax.legend()
  ax.set_xlabel("X (mètres)")
  ax.set_ylabel("Y (mètres)")
  plt.grid(True, alpha=0.3)
  plt.show()