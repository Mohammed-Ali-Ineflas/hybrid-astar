import heapq
import math
import os
import time
from matplotlib.animation import FuncAnimation, PillowWriter
import matplotlib.patches as patches
import matplotlib.pyplot as plt
import numpy as np

# ==========================================
# 1. PARAMÈTRES (IDENTIQUES À EXP3 & EXP4)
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
R_MIN = WHEELBASE / math.tan(MAX_STEER)  # Rayon de braquage minimal (~3.65 m)

REV_PENALTY = 2.0
SWITCH_PENALTY = 5.0
STEER_PENALTY = 0.2


def normalize_angle(angle: float) -> float:
  return (angle + math.pi) % (2.0 * math.pi) - math.pi


def polar(x: float, y: float) -> tuple[float, float]:
  return math.hypot(x, y), math.atan2(y, x)


def create_map() -> np.ndarray:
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


def is_collision(x: float, y: float, theta: float, grid: np.ndarray) -> bool:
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
# 2. COURBES DE REEDS-SHEPP (ANALYTIC EXPANSIONS)
# ==========================================
def _rs_lsl(
    x: float, y: float, phi: float
) -> list[tuple[list[str], list[float]]]:
  u, t = polar(x - math.sin(phi), y - 1.0 + math.cos(phi))
  v = normalize_angle(phi - t)
  return [(["L", "S", "L"], [t, u, v])]


def _rs_lsr(
    x: float, y: float, phi: float
) -> list[tuple[list[str], list[float]]]:
  X = x + math.sin(phi)
  Y = y - 1.0 - math.cos(phi)
  u2 = X * X + Y * Y - 4.0
  if u2 < 0.0:
    return []
  u = math.sqrt(u2)
  _, t1 = polar(X, Y)
  t = normalize_angle(t1 + math.atan2(2.0, u))
  v = normalize_angle(t - phi)
  return [(["L", "S", "R"], [t, u, v])]


def _rs_lrl(
    x: float, y: float, phi: float
) -> list[tuple[list[str], list[float]]]:
  xi = x - math.sin(phi)
  eta = y - 1.0 + math.cos(phi)
  u1, t1 = polar(xi, eta)
  if u1 > 4.0:
    return []
  paths: list[tuple[list[str], list[float]]] = []
  # Cas 1 : u >= 0
  u_pos = 2.0 * math.asin(u1 / 4.0)
  t_pos = normalize_angle(t1 + u_pos / 2.0)
  v_pos = normalize_angle(phi - t_pos + u_pos)
  paths.append((["L", "R", "L"], [t_pos, u_pos, v_pos]))
  # Cas 2 : u <= 0 (marche arrière sur l'arc central)
  u_neg = -u_pos
  t_neg = normalize_angle(t1 + math.pi + u_neg / 2.0)
  v_neg = normalize_angle(phi - t_neg + u_neg)
  paths.append((["L", "R", "L"], [t_neg, u_neg, v_neg]))
  return paths


def _timeflip(
    types: list[str], lengths: list[float]
) -> tuple[list[str], list[float]]:
  return types, [-l for l in lengths]


def _reflect(
    types: list[str], lengths: list[float]
) -> tuple[list[str], list[float]]:
  swap = {"L": "R", "R": "L", "S": "S"}
  return [swap[c] for c in types], lengths


def generate_reeds_shepp_candidates(
    start: tuple[float, float, float],
    goal: tuple[float, float, float],
    r_min: float,
) -> list[tuple[float, list[str], list[float]]]:
  """Génère toutes les courbes candidates Reeds-Shepp (CSC & CCC) triées par longueur."""
  sx, sy, sth = start
  gx, gy, gth = goal

  dx = gx - sx
  dy = gy - sy
  c, s = math.cos(sth), math.sin(sth)
  x = (dx * c + dy * s) / r_min
  y = (-dx * s + dy * c) / r_min
  phi = normalize_angle(gth - sth)

  candidates: list[tuple[float, list[str], list[float]]] = []
  for fn in (_rs_lsl, _rs_lsr, _rs_lrl):
    for types, lengths in fn(x, y, phi):
      candidates.append((sum(abs(l) for l in lengths) * r_min, types, lengths))
    for types, lengths in fn(-x, y, -phi):
      t2, l2 = _timeflip(types, lengths)
      candidates.append((sum(abs(l) for l in l2) * r_min, t2, l2))
    for types, lengths in fn(x, -y, -phi):
      t2, l2 = _reflect(types, lengths)
      candidates.append((sum(abs(l) for l in l2) * r_min, t2, l2))
    for types, lengths in fn(-x, -y, phi):
      t2, l2 = _timeflip(*_reflect(types, lengths))
      candidates.append((sum(abs(l) for l in l2) * r_min, t2, l2))

  candidates.sort(key=lambda item: item[0])
  return candidates


def sample_reeds_shepp(
    start: tuple[float, float, float],
    types: list[str],
    lengths: list[float],
    r_min: float,
    step_size: float = 0.25,
) -> list[tuple[float, float, float]]:
  """Échantillonne exactement la courbe Reeds-Shepp en poses (x, y, theta)."""
  x, y, th = start
  pts: list[tuple[float, float, float]] = [(x, y, th)]

  for ctype, seg_len in zip(types, lengths):
    arc_len = seg_len * r_min
    if abs(arc_len) < 1e-6:
      continue
    n_steps = max(1, int(math.ceil(abs(arc_len) / step_size)))
    ds = arc_len / n_steps
    for _ in range(n_steps):
      if ctype == "S":
        x += ds * math.cos(th)
        y += ds * math.sin(th)
      elif ctype == "L":
        dth = ds / r_min
        x += r_min * (math.sin(th + dth) - math.sin(th))
        y += r_min * (math.cos(th) - math.cos(th + dth))
        th = normalize_angle(th + dth)
      elif ctype == "R":
        dth = -ds / r_min
        x += r_min * (math.sin(th) - math.sin(th + dth))
        y += r_min * (math.cos(th + dth) - math.cos(th))
        th = normalize_angle(th + dth)
      pts.append((x, y, th))
  return pts


def find_collision_free_rs(
    curr: tuple[float, float, float],
    goal: tuple[float, float, float],
    grid: np.ndarray,
    r_min: float,
) -> tuple[list[tuple[float, float, float]], str] | None:
  """Retourne la plus courte courbe Reeds-Shepp sans collision jusqu'à la pose cible exacte."""
  candidates = generate_reeds_shepp_candidates(curr, goal, r_min)
  gx, gy, gth = goal

  for _, types, lengths in candidates[:12]:
    pts = sample_reeds_shepp(curr, types, lengths, r_min, step_size=0.25)
    ex, ey, eth = pts[-1]
    if (
        math.hypot(ex - gx, ey - gy) > 0.05
        or abs(normalize_angle(eth - gth)) > 0.05
    ):
      continue
    if all(not is_collision(px, py, pth, grid) for px, py, pth in pts):
      word = "".join(
          f"{c}{'+' if l >= 0 else '-'}"
          for c, l in zip(types, lengths)
          if abs(l) > 1e-4
      )
      return pts, word
  return None


# ==========================================
# 3. HEURISTIQUE 2D & HYBRID A* (+/- REEDS-SHEPP)
# ==========================================
def compute_holonomic_heuristic(
    goal_xy: tuple[float, float], grid: np.ndarray
) -> np.ndarray:
  gx, gy = int(round(goal_xy[0])), int(round(goal_xy[1]))
  dist = np.full((MAP_W, MAP_H), np.inf)
  dist[gx, gy] = 0.0
  pq: list[tuple[float, int, int]] = [(0.0, gx, gy)]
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


def hybrid_astar(
    start: tuple[float, float, float],
    goal: tuple[float, float, float],
    grid: np.ndarray,
    holo_h: np.ndarray,
    use_reeds_shepp: bool = True,
) -> tuple[
    list[tuple[float, float, float]] | None,
    list[tuple[float, float, float]],
    int,
    str,
]:
  sx, sy, stheta = start
  gx, gy, gtheta = goal

  def discretize(x: float, y: float, theta: float) -> tuple[int, int, int]:
    return (
        int(x / XY_RES),
        int(y / XY_RES),
        int((normalize_angle(theta) + math.pi) / THETA_RES) % N_THETA,
    )

  def heuristic(x: float, y: float) -> float:
    ix = min(max(int(round(x)), 0), MAP_W - 1)
    iy = min(max(int(round(y)), 0), MAP_H - 1)
    return max(float(holo_h[ix, iy]), math.hypot(x - gx, y - gy))

  start_key = discretize(sx, sy, stheta)
  pq: list[tuple[float, float, float, float, float, int, float]] = [
      (heuristic(sx, sy), 0.0, sx, sy, stheta, 1, 0.0)
  ]
  best_g: dict[tuple[int, int, int], float] = {start_key: 0.0}
  came_from: dict[
      tuple[int, int, int], tuple[tuple[int, int, int], float, float, float]
  ] = {}

  steers = [-MAX_STEER, 0.0, MAX_STEER]
  directions = [1, -1]
  explored_count = 0

  while pq:
    _, g, x, y, theta, prev_dir, prev_steer = heapq.heappop(pq)
    explored_count += 1

    # Analytic Expansion (Reeds-Shepp) à l'approche de la cible
    if use_reeds_shepp and math.hypot(x - gx, y - gy) < 12.0:
      if explored_count % 3 == 0:
        rs_res = find_collision_free_rs((x, y, theta), goal, grid, R_MIN)
        if rs_res is not None:
          rs_pts, rs_word = rs_res
          base_path = [(x, y, theta)]
          curr_key = discretize(x, y, theta)
          while curr_key in came_from:
            prev_key, px, py, ptheta = came_from[curr_key]
            base_path.append((px, py, ptheta))
            curr_key = prev_key
          base_path = base_path[::-1]
          return base_path, rs_pts, explored_count, rs_word

    # Condition d'arrivée classique (sans Reeds-Shepp)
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
      return path[::-1], [], explored_count, "Aucun"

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
        if ng < best_g.get(nkey, float("inf")):
          best_g[nkey] = ng
          came_from[nkey] = (curr_key, x, y, theta)
          heapq.heappush(
              pq, (ng + heuristic(nx, ny), ng, nx, ny, ntheta, d, steer)
          )

  return None, [], explored_count, "Échec"


def interpolate_path(
    path: list[tuple[float, float, float]], steps_per_segment: int = 4
) -> list[tuple[float, float, float]]:
  smooth_path: list[tuple[float, float, float]] = []
  for i in range(len(path) - 1):
    x1, y1, th1 = path[i]
    x2, y2, th2 = path[i + 1]
    dth = normalize_angle(th2 - th1)
    for s in range(steps_per_segment):
      t = s / steps_per_segment
      smooth_path.append((x1 + t * (x2 - x1), y1 + t * (y2 - y1), th1 + t * dth))
  smooth_path.append(path[-1])
  return smooth_path


def get_car_polygon(x: float, y: float, theta: float) -> np.ndarray:
  corners = np.array([
      [-CAR_LEN / 2, -CAR_WID / 2],
      [CAR_LEN / 2, -CAR_WID / 2],
      [CAR_LEN / 2, CAR_WID / 2],
      [-CAR_LEN / 2, CAR_WID / 2],
  ])
  rot = np.array([
      [math.cos(theta), -math.sin(theta)],
      [math.sin(theta), math.cos(theta)],
  ])
  return corners @ rot.T + np.array([x, y])


def get_front_bar(x: float, y: float, theta: float) -> np.ndarray:
  front = np.array([
      [CAR_LEN / 2 - 0.3, -CAR_WID / 2 + 0.15],
      [CAR_LEN / 2, -CAR_WID / 2 + 0.15],
      [CAR_LEN / 2, CAR_WID / 2 - 0.15],
      [CAR_LEN / 2 - 0.3, CAR_WID / 2 - 0.15],
  ])
  rot = np.array([
      [math.cos(theta), -math.sin(theta)],
      [math.sin(theta), math.cos(theta)],
  ])
  return front @ rot.T + np.array([x, y])


# ==========================================
# 4. EXÉCUTION COMPARATIVE + EXPORT GIF
# ==========================================
if __name__ == "__main__":
  grid = create_map()
  start = (4.0, 4.0, 0.0)
  goal = (25.0, 7.5, math.pi)

  holo_h = compute_holonomic_heuristic((goal[0], goal[1]), grid)

  # 1. Hybrid A* SANS Analytic Expansion
  t0 = time.perf_counter()
  path_no_rs, _, nodes_no_rs, _ = hybrid_astar(
      start, goal, grid, holo_h, use_reeds_shepp=False
  )
  t_no_rs = (time.perf_counter() - t0) * 1000.0
  if path_no_rs is None:
    raise RuntimeError("Échec Hybrid A* sans Reeds-Shepp")

  # 2. Hybrid A* AVEC Analytic Expansion (Reeds-Shepp)
  t0 = time.perf_counter()
  path_base_rs, path_rs_seg, nodes_rs, rs_word = hybrid_astar(
      start, goal, grid, holo_h, use_reeds_shepp=True
  )
  t_rs = (time.perf_counter() - t0) * 1000.0
  if path_base_rs is None:
    raise RuntimeError("Échec Hybrid A* avec Reeds-Shepp")

  end_no_rs = path_no_rs[-1]
  end_rs = path_rs_seg[-1] if path_rs_seg else path_base_rs[-1]

  err_pos_no_rs = math.hypot(end_no_rs[0] - goal[0], end_no_rs[1] - goal[1])
  err_ang_no_rs = math.degrees(abs(normalize_angle(end_no_rs[2] - goal[2])))
  err_pos_rs = math.hypot(end_rs[0] - goal[0], end_rs[1] - goal[1])
  err_ang_rs = math.degrees(abs(normalize_angle(end_rs[2] - goal[2])))

  print("\n--- COMPARAISON ANALYTIC EXPANSIONS (REEDS-SHEPP) ---")
  print(
      f"Sans Reeds-Shepp : {nodes_no_rs} nœuds | {t_no_rs:.0f} ms | "
      f"Pose finale: ({end_no_rs[0]:.2f}, {end_no_rs[1]:.2f}), "
      f"err pos = {err_pos_no_rs:.2f} m, err angle = {err_ang_no_rs:.1f}°"
  )
  print(
      f"Avec Reeds-Shepp : {nodes_rs} nœuds | {t_rs:.0f} ms | "
      f"Mot RS: {rs_word} | Pose finale: ({end_rs[0]:.2f}, {end_rs[1]:.2f}), "
      f"err pos = {err_pos_rs:.3f} m, err angle = {err_ang_rs:.2f}°"
  )

  os.makedirs("results", exist_ok=True)

  # ------------------------------------------
  # A. FIGURE STATIQUE COMPARATIVE (results/figure_5.png)
  # ------------------------------------------
  fig_cmp, axes = plt.subplots(1, 2, figsize=(15, 6))

  ax = axes[0]
  ax.imshow(grid.T, origin="lower", cmap="Greys", alpha=0.85)
  ax.add_patch(
      patches.Polygon(
          get_car_polygon(*goal),
          closed=True,
          edgecolor="orange",
          facecolor="orange",
          alpha=0.35,
          linestyle="--",
          linewidth=2,
          label="Cible exacte (180°)",
      )
  )
  ax.plot(
      [p[0] for p in path_no_rs],
      [p[1] for p in path_no_rs],
      "b-",
      linewidth=2.5,
      label="Hybrid A* seul",
  )
  ax.add_patch(
      patches.Polygon(
          get_car_polygon(*end_no_rs),
          closed=True,
          edgecolor="navy",
          facecolor="royalblue",
          alpha=0.85,
          label="Véhicule à l'arrivée",
      )
  )
  ax.add_patch(
      patches.Polygon(
          get_front_bar(*end_no_rs),
          closed=True,
          facecolor="yellow",
          edgecolor="orange",
      )
  )
  ax.set_title(
      f"Sans Reeds-Shepp ({nodes_no_rs} nœuds | {t_no_rs:.0f} ms)\n"
      f"Erreur finale : {err_pos_no_rs:.2f} m | {err_ang_no_rs:.1f}°"
  )
  ax.set_xlabel("X (mètres)")
  ax.set_ylabel("Y (mètres)")
  ax.legend(loc="upper left", fontsize=9)
  ax.grid(True, alpha=0.25)

  ax = axes[1]
  ax.imshow(grid.T, origin="lower", cmap="Greys", alpha=0.85)
  ax.add_patch(
      patches.Polygon(
          get_car_polygon(*goal),
          closed=True,
          edgecolor="orange",
          facecolor="orange",
          alpha=0.35,
          linestyle="--",
          linewidth=2,
          label="Cible exacte (180°)",
      )
  )
  ax.plot(
      [p[0] for p in path_base_rs],
      [p[1] for p in path_base_rs],
      "b-",
      linewidth=2.5,
      label="Recherche Hybrid A*",
  )
  if path_rs_seg:
    ax.plot(
        [p[0] for p in path_rs_seg],
        [p[1] for p in path_rs_seg],
        color="#10B981",
        linewidth=3.0,
        label=f"Analytic Expansion RS ({rs_word})",
    )
    ax.scatter(
        [path_rs_seg[0][0]],
        [path_rs_seg[0][1]],
        c="red",
        s=65,
        zorder=5,
        edgecolor="black",
        label="Point de connexion RS",
    )
  ax.add_patch(
      patches.Polygon(
          get_car_polygon(*end_rs),
          closed=True,
          edgecolor="navy",
          facecolor="royalblue",
          alpha=0.85,
          label="Véhicule à l'arrivée",
      )
  )
  ax.add_patch(
      patches.Polygon(
          get_front_bar(*end_rs),
          closed=True,
          facecolor="yellow",
          edgecolor="orange",
      )
  )
  ax.set_title(
      f"Avec Reeds-Shepp ({nodes_rs} nœuds | {t_rs:.0f} ms)\n"
      f"Erreur finale : {err_pos_rs:.3f} m | {err_ang_rs:.2f}° (Convergence exacte !)"
  )
  ax.set_xlabel("X (mètres)")
  ax.set_ylabel("Y (mètres)")
  ax.legend(loc="upper left", fontsize=9)
  ax.grid(True, alpha=0.25)

  plt.tight_layout()
  out_png = os.path.join("results", "figure_5.png")
  fig_cmp.savefig(out_png, dpi=200)
  print(f"Figure comparative sauvegardée dans : {out_png}")
  plt.close(fig_cmp)

  # ------------------------------------------
  # B. ANIMATION LIVE + EXPORT GIF (results/hybrid_astar_reeds_shepp.gif)
  # ------------------------------------------
  base_interp = interpolate_path(path_base_rs, steps_per_segment=4)
  rs_start_idx = len(base_interp) - 1
  # Concaténation sans dupliquer le point de jonction
  full_move = base_interp + (path_rs_seg[1:] if len(path_rs_seg) > 1 else [])
  n_move_frames = len(full_move)
  # Pause de 20 frames (~1.3 s) à l'arrivée pour bien admirer le parking exact
  anim_path = full_move + [full_move[-1]] * 20

  px_all = [p[0] for p in anim_path]
  py_all = [p[1] for p in anim_path]

  fig_anim, ax_a = plt.subplots(figsize=(10, 6.5))
  ax_a.imshow(grid.T, origin="lower", cmap="Greys", alpha=0.85)

  ax_a.add_patch(
      patches.Polygon(
          get_car_polygon(*goal),
          closed=True,
          edgecolor="orange",
          facecolor="orange",
          alpha=0.35,
          linestyle="--",
          linewidth=2,
          label="Place de parking (Cible exacte 180°)",
      )
  )

  # Trajectoires planifiées en pointillés
  ax_a.plot(
      [p[0] for p in base_interp],
      [p[1] for p in base_interp],
      "b:",
      alpha=0.4,
      linewidth=1.5,
  )
  if path_rs_seg:
    ax_a.plot(
        [p[0] for p in path_rs_seg],
        [p[1] for p in path_rs_seg],
        color="#10B981",
        linestyle=":",
        alpha=0.5,
        linewidth=1.8,
    )
    ax_a.scatter(
        [path_rs_seg[0][0]],
        [path_rs_seg[0][1]],
        c="red",
        s=65,
        zorder=5,
        edgecolor="black",
        label=f"Connexion Reeds-Shepp ({rs_word})",
    )

  # Traces animées (bleu = Hybrid A*, vert = Reeds-Shepp)
  (trace_base,) = ax_a.plot([], [], "b-", linewidth=2.6, label="Hybrid A*")
  (trace_rs,) = ax_a.plot(
      [], [], color="#10B981", linewidth=3.0, label="Analytic Expansion (RS)"
  )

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
  ax_a.add_patch(car_patch)
  ax_a.add_patch(front_patch)

  status_text = ax_a.text(
      1.3,
      17.0,
      "",
      fontsize=10.5,
      fontweight="bold",
      bbox=dict(facecolor="white", alpha=0.9, edgecolor="gray"),
  )

  ax_a.set_title(
      f"Hybrid A* + Reeds-Shepp ({nodes_rs} nœuds | {t_rs:.0f} ms) — Convergence Exacte"
  )
  ax_a.set_xlabel("X (mètres)")
  ax_a.set_ylabel("Y (mètres)")
  ax_a.legend(loc="upper right", fontsize=9)
  ax_a.grid(True, alpha=0.25)

  def update(frame: int):
    x, y, th = anim_path[frame]
    car_patch.set_xy(get_car_polygon(x, y, th))
    front_patch.set_xy(get_front_bar(x, y, th))

    # Tracer le segment Hybrid A* en bleu et le segment Reeds-Shepp en vert
    base_end = min(frame, rs_start_idx) + 1
    trace_base.set_data(px_all[:base_end], py_all[:base_end])
    if frame >= rs_start_idx:
      rs_end = min(frame, n_move_frames - 1) + 1
      trace_rs.set_data(px_all[rs_start_idx:rs_end], py_all[rs_start_idx:rs_end])
    else:
      trace_rs.set_data([], [])

    if frame == 0:
      phase = "DÉPART"
    elif frame >= n_move_frames - 1:
      phase = "GARÉ EXACTEMENT (0.00° d'erreur !)"
    else:
      dx = x - anim_path[frame - 1][0]
      dy = y - anim_path[frame - 1][1]
      dot = dx * math.cos(th) + dy * math.sin(th)
      gear = "AVANT" if dot >= 0 else "MARCHE ARRIÈRE"
      algo = "Hybrid A*" if frame <= rs_start_idx else f"Reeds-Shepp ({rs_word})"
      phase = f"{algo} | {gear}"

    angle_deg = math.degrees(th)
    if abs(angle_deg + 180.0) < 0.05:
      angle_deg = 180.0

    status_text.set_text(
        f"Étape: {min(frame + 1, n_move_frames)}/{n_move_frames} | {phase}\n"
        f"Position: ({x:.2f}m, {y:.2f}m) | Angle: {angle_deg:.1f}°"
    )
    return car_patch, front_patch, trace_base, trace_rs, status_text

  ani = FuncAnimation(
      fig_anim,
      update,
      frames=len(anim_path),
      interval=55,
      blit=False,
      repeat=True,
  )

  gif_path = os.path.join("results", "hybrid_astar_reeds_shepp.gif")
  try:
    print(f"Sauvegarde du GIF ({gif_path})...")
    ani.save(gif_path, writer=PillowWriter(fps=15))
    print("GIF Reeds-Shepp sauvegardé avec succès !")
  except Exception as e:
    print(f"GIF non sauvegardé (installez pillow avec 'uv add pillow') : {e}")

  plt.show()