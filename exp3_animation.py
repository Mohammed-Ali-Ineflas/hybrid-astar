import heapq
import math
import os
from matplotlib.animation import FuncAnimation, PillowWriter
import matplotlib.patches as patches
import matplotlib.pyplot as plt
import numpy as np

# ==========================================
# 1. PARAMÈTRES DU VÉHICULE ET DE LA GRILLE
# ==========================================
MAP_W, MAP_H = 30, 20
XY_RES = 1.0
THETA_RES = np.deg2rad(15)
N_THETA = int(2 * np.pi / THETA_RES)

WHEELBASE = 2.5
CAR_LEN = 3.6
CAR_WID = 1.8
MAX_STEER = 0.6
STEP_SIZE = 1.2

REV_PENALTY = 2.0
SWITCH_PENALTY = 5.0
STEER_PENALTY = 0.2


def normalize_angle(angle):
  return (angle + np.pi) % (2 * np.pi) - np.pi


# ==========================================
# 2. CARTE ET COLLISION (3 CERCLES)
# ==========================================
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
# 3. HEURISTIQUE 2D ET HYBRID A*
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

  def heuristic(x, y, theta):
    ix = min(max(int(round(x)), 0), MAP_W - 1)
    iy = min(max(int(round(y)), 0), MAP_H - 1)
    return max(holo_h[ix, iy], math.hypot(x - gx, y - gy))

  start_key = discretize(sx, sy, stheta)
  pq = [(heuristic(sx, sy, stheta), 0.0, sx, sy, stheta, 1, 0.0)]
  best_g = {start_key: 0.0}
  came_from = {}

  steers = [-MAX_STEER, 0.0, MAX_STEER]
  directions = [1, -1]

  while pq:
    _, g, x, y, theta, prev_dir, prev_steer = heapq.heappop(pq)

    # [MODIF 1] Tolérance plus précise + snap final vers la cible exacte
    if (
            abs(x - gx) < 0.8
            and abs(y - gy) < 0.4
            and abs(normalize_angle(theta - gtheta)) < 0.20
        ):
          path = [(x, y, theta)]  # Sans snap latéral artificiel !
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
              pq, (ng + heuristic(nx, ny, ntheta), ng, nx, ny, ntheta, d, steer)
          )
  return None


# ==========================================
# 4. INTERPOLATION FLUIDE POUR L'ANIMATION
# ==========================================
def interpolate_path(path, steps_per_segment=4):
  smooth_path = []
  for i in range(len(path) - 1):
    x1, y1, th1 = path[i]
    x2, y2, th2 = path[i + 1]
    dth = normalize_angle(th2 - th1)
    for s in range(steps_per_segment):
      t = s / steps_per_segment
      smooth_path.append((x1 + t * (x2 - x1), y1 + t * (y2 - y1), th1 + t * dth))
  smooth_path.append(path[-1])
  return smooth_path


def get_car_polygon(x, y, theta):
  corners = np.array([
      [-CAR_LEN / 2, -CAR_WID / 2],
      [CAR_LEN / 2, -CAR_WID / 2],
      [CAR_LEN / 2, CAR_WID / 2],
      [-CAR_LEN / 2, CAR_WID / 2],
  ])
  rot = np.array(
      [[math.cos(theta), -math.sin(theta)], [math.sin(theta), math.cos(theta)]]
  )
  return corners @ rot.T + np.array([x, y])


def get_front_bar(x, y, theta):
  front = np.array([
      [CAR_LEN / 2 - 0.3, -CAR_WID / 2 + 0.15],
      [CAR_LEN / 2, -CAR_WID / 2 + 0.15],
      [CAR_LEN / 2, CAR_WID / 2 - 0.15],
      [CAR_LEN / 2 - 0.3, CAR_WID / 2 - 0.15],
  ])
  rot = np.array(
      [[math.cos(theta), -math.sin(theta)], [math.sin(theta), math.cos(theta)]]
  )
  return front @ rot.T + np.array([x, y])


# ==========================================
# 5. EXÉCUTION ET ANIMATION LIVE + GIF
# ==========================================
if __name__ == "__main__":
  grid = create_map()
  start = (4.0, 4.0, 0.0)
  goal = (25.0, 7.5, np.pi)

  print("Calcul de la trajectoire Hybrid A*...")
  holo_h = compute_holonomic_heuristic((goal[0], goal[1]), grid)
  raw_path = hybrid_astar(start, goal, grid, holo_h)

  if not raw_path:
    print("Aucun chemin trouvé !")
    exit()

  anim_path = interpolate_path(raw_path, steps_per_segment=4)
  n_move_frames = len(anim_path)
  # [MODIF 2] Pause de 15 frames (1 seconde) à la fin quand la voiture est garée
  anim_path = anim_path + [anim_path[-1]] * 15

  px_all = [p[0] for p in anim_path]
  py_all = [p[1] for p in anim_path]

  fig, ax = plt.subplots(figsize=(10, 6.5))
  ax.imshow(grid.T, origin="lower", cmap="Greys", alpha=0.85)

  goal_poly = patches.Polygon(
      get_car_polygon(*goal),
      closed=True,
      edgecolor="orange",
      facecolor="orange",
      alpha=0.35,
      linestyle="--",
      linewidth=2,
      label="Place de parking (Cible)",
  )
  ax.add_patch(goal_poly)

  ax.plot(
      px_all,
      py_all,
      "b:",
      alpha=0.4,
      linewidth=1.5,
      label="Trajectoire planifiée",
  )

  (trace_line,) = ax.plot([], [], "b-", linewidth=2.5)
  car_patch = patches.Polygon(
      get_car_polygon(*anim_path[0]),
      closed=True,
      edgecolor="navy",
      facecolor="royalblue",
      alpha=0.9,
      label="Véhicule autonome",
  )
  front_patch = patches.Polygon(
      get_front_bar(*anim_path[0]),
      closed=True,
      facecolor="yellow",
      edgecolor="orange",
  )
  ax.add_patch(car_patch)
  ax.add_patch(front_patch)

  status_text = ax.text(
      1.5,
      17.5,
      "",
      fontsize=11,
      fontweight="bold",
      bbox=dict(facecolor="white", alpha=0.85, edgecolor="gray"),
  )

  ax.set_title(
      "Simulation Hybrid A* — Stationnement Autonome (Dolgov et al., 2008)"
  )
  ax.set_xlabel("X (mètres)")
  ax.set_ylabel("Y (mètres)")
  ax.legend(loc="upper right")
  plt.grid(True, alpha=0.25)

  def update(frame):
    x, y, th = anim_path[frame]
    car_patch.set_xy(get_car_polygon(x, y, th))
    front_patch.set_xy(get_front_bar(x, y, th))
    trace_line.set_data(px_all[: frame + 1], py_all[: frame + 1])

    if frame == 0:
      mode = "DÉPART"
    elif frame >= n_move_frames - 1:
      mode = "GARÉ AVEC SUCCÈS !"
    else:
      dx = x - anim_path[frame - 1][0]
      dy = y - anim_path[frame - 1][1]
      dot = dx * math.cos(th) + dy * math.sin(th)
      mode = "MARCHE AVANT" if dot >= 0 else "MARCHE ARRIÈRE (Créneau)"

    status_text.set_text(
        f"Étape: {min(frame+1, n_move_frames)}/{n_move_frames} |"
        f" {mode}\nPosition: ({x:.1f}m, {y:.1f}m) | Angle:"
        f" {math.degrees(th):.0f}°"
    )
    return car_patch, front_patch, trace_line, status_text

  ani = FuncAnimation(
      fig, update, frames=len(anim_path), interval=60, blit=False, repeat=True
  )

  # [MODIF 3] Sauvegarde propre dans le dossier results/
  os.makedirs("results", exist_ok=True)
  gif_path = os.path.join("results", "hybrid_astar_parking.gif")
  try:
    print(f"Sauvegarde du GIF ({gif_path})...")
    ani.save(gif_path, writer=PillowWriter(fps=15))
    print("GIF sauvegardé avec succès !")
  except Exception as e:
    print(f"GIF non sauvegardé (installez pillow avec 'uv add pillow') : {e}")

  plt.show()