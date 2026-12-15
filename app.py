import heapq
import math
import os
import time

import matplotlib.patches as patches
import matplotlib.pyplot as plt
import numpy as np
from scipy.ndimage import distance_transform_edt, map_coordinates
from scipy.optimize import minimize
import streamlit as st

# ==========================================
# CONFIGURATION DE LA PAGE STREAMLIT
# ==========================================
st.set_page_config(
    page_title="Hybrid A* — Autonomous Path Planning",
    page_icon="🚗",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown(
    """
    <style>
    .hero-box {
        background: linear-gradient(135deg, #0F172A 0%, #1E293B 100%);
        padding: 1.4rem 1.8rem;
        border-radius: 12px;
        border-left: 6px solid #0284C7;
        color: white;
        margin-bottom: 1.2rem;
    }
    .hero-title {
        font-size: 1.8rem;
        font-weight: 700;
        margin: 0;
        color: #F8FAFC;
    }
    .hero-sub {
        font-size: 0.95rem;
        color: #CBD5E1;
        margin-top: 0.35rem;
    }
    </style>
    """,
    unsafe_allow_html=True,
)

# ==========================================
# PARAMÈTRES GLOBAUX DE L'ENVIRONNEMENT
# ==========================================
MAP_W, MAP_H = 30, 20
XY_RES = 1.0
THETA_RES = np.deg2rad(15)
N_THETA = int(2 * np.pi / THETA_RES)

WHEELBASE = 2.5
CAR_LEN = 3.6
CAR_WID = 1.8
STEP_SIZE = 1.2
STEER_PENALTY = 0.2


def normalize_angle(angle: float) -> float:
  return (angle + math.pi) % (2.0 * math.pi) - math.pi


def polar(x: float, y: float) -> tuple[float, float]:
  return math.hypot(x, y), math.atan2(y, x)


@st.cache_data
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
# A* CLASSIQUE (2D BASELINE)
# ==========================================
@st.cache_data
def classic_astar(
    start_xy: tuple[float, float],
    goal_xy: tuple[float, float],
    grid: np.ndarray,
) -> tuple[list[tuple[int, int]] | None, int]:
  sx, sy = int(round(start_xy[0])), int(round(start_xy[1]))
  gx, gy = int(round(goal_xy[0])), int(round(goal_xy[1]))
  pq: list[tuple[float, float, int, int]] = [
      (math.hypot(sx - gx, sy - gy), 0.0, sx, sy)
  ]
  best_g: dict[tuple[int, int], float] = {(sx, sy): 0.0}
  came_from: dict[tuple[int, int], tuple[int, int]] = {}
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
  nodes = 0
  while pq:
    _, g, x, y = heapq.heappop(pq)
    nodes += 1
    if (x, y) == (gx, gy):
      path = [(x, y)]
      curr = (x, y)
      while curr in came_from:
        curr = came_from[curr]
        path.append(curr)
      return path[::-1], nodes
    for dx, dy, c in moves:
      nx, ny = x + dx, y + dy
      if 0 <= nx < MAP_W and 0 <= ny < MAP_H and grid[nx, ny] == 0:
        ng = g + c
        if ng < best_g.get((nx, ny), float("inf")):
          best_g[(nx, ny)] = ng
          came_from[(nx, ny)] = (x, y)
          heapq.heappush(pq, (ng + math.hypot(nx - gx, ny - gy), ng, nx, ny))
  return None, nodes


# ==========================================
# HEURISTIQUE HOLONOMIC-WITH-OBSTACLES (DIJKSTRA 2D)
# ==========================================
@st.cache_data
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


# ==========================================
# COURBES DE REEDS-SHEPP (ANALYTIC EXPANSIONS)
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
  u_pos = 2.0 * math.asin(u1 / 4.0)
  t_pos = normalize_angle(t1 + u_pos / 2.0)
  v_pos = normalize_angle(phi - t_pos + u_pos)
  paths.append((["L", "R", "L"], [t_pos, u_pos, v_pos]))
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
  sx, sy, sth = start
  gx, gy, gth = goal
  dx, dy = gx - sx, gy - sy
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
# HYBRID A* CONFIGURABLE (AVEC CACHE)
# ==========================================
@st.cache_data
def run_hybrid_astar(
    start: tuple[float, float, float],
    goal: tuple[float, float, float],
    grid: np.ndarray,
    holo_h: np.ndarray,
    use_holo: bool = True,
    use_reeds_shepp: bool = True,
    max_steer: float = 0.6,
    rev_penalty: float = 2.0,
    switch_penalty: float = 5.0,
    max_nodes: int = 12000,
) -> tuple[
    list[tuple[float, float, float]] | None,
    list[tuple[float, float, float]],
    list[tuple[float, float]],
    int,
    str,
    float,
]:
  t0 = time.perf_counter()
  sx, sy, stheta = start
  gx, gy, gtheta = goal
  r_min = WHEELBASE / math.tan(max_steer)

  def discretize(x: float, y: float, theta: float) -> tuple[int, int, int]:
    return (
        int(x / XY_RES),
        int(y / XY_RES),
        int((normalize_angle(theta) + math.pi) / THETA_RES) % N_THETA,
    )

  def heuristic(x: float, y: float) -> float:
    h_euc = math.hypot(x - gx, y - gy)
    if not use_holo:
      return h_euc
    ix = min(max(int(round(x)), 0), MAP_W - 1)
    iy = min(max(int(round(y)), 0), MAP_H - 1)
    return max(float(holo_h[ix, iy]), h_euc)

  start_key = discretize(sx, sy, stheta)
  pq: list[tuple[float, float, float, float, float, int, float]] = [
      (heuristic(sx, sy), 0.0, sx, sy, stheta, 1, 0.0)
  ]
  best_g: dict[tuple[int, int, int], float] = {start_key: 0.0}
  came_from: dict[
      tuple[int, int, int], tuple[tuple[int, int, int], float, float, float]
  ] = {}
  explored_xy: list[tuple[float, float]] = []

  steers = [-max_steer, 0.0, max_steer]
  directions = [1, -1]
  explored_count = 0

  while pq and explored_count < max_nodes:
    _, g, x, y, theta, prev_dir, prev_steer = heapq.heappop(pq)
    explored_count += 1
    explored_xy.append((x, y))

    if use_reeds_shepp and math.hypot(x - gx, y - gy) < 12.0:
      if explored_count % 3 == 0:
        rs_res = find_collision_free_rs((x, y, theta), goal, grid, r_min)
        if rs_res is not None:
          rs_pts, rs_word = rs_res
          base_path = [(x, y, theta)]
          curr_key = discretize(x, y, theta)
          while curr_key in came_from:
            prev_key, px, py, ptheta = came_from[curr_key]
            base_path.append((px, py, ptheta))
            curr_key = prev_key
          elapsed = (time.perf_counter() - t0) * 1000.0
          return (
              base_path[::-1],
              rs_pts,
              explored_xy,
              explored_count,
              rs_word,
              elapsed,
          )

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
      elapsed = (time.perf_counter() - t0) * 1000.0
      return path[::-1], [], explored_xy, explored_count, "Aucun", elapsed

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
        step_cost = STEP_SIZE * (rev_penalty if d == -1 else 1.0)
        if d != prev_dir:
          step_cost += switch_penalty
        step_cost += STEER_PENALTY * abs(steer - prev_steer)
        ng = g + step_cost
        if ng < best_g.get(nkey, float("inf")):
          best_g[nkey] = ng
          came_from[nkey] = (curr_key, x, y, theta)
          heapq.heappush(
              pq, (ng + heuristic(nx, ny), ng, nx, ny, ntheta, d, steer)
          )

  elapsed = (time.perf_counter() - t0) * 1000.0
  return None, [], explored_xy, explored_count, "Échec", elapsed


# ==========================================
# VORONOI & LISSAGE GRADIENT CONJUGUÉ (AVEC CACHE)
# ==========================================
@st.cache_data
def compute_voronoi_field(
    grid: np.ndarray, alpha: float = 2.0, d_o_max: float = 6.0
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
  free = grid == 0
  res_edt = distance_transform_edt(free, return_indices=True)
  assert isinstance(res_edt, tuple)
  d_obs, indices = res_edt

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
          if math.hypot(ox - nox, oy - noy) >= 3.0:
            gvd[x, y] = True
            break

  d_vor = distance_transform_edt(~gvd)
  assert isinstance(d_vor, np.ndarray)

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


def detect_cusps(pts: np.ndarray) -> set[int]:
  fixed = {0, len(pts) - 1}
  for i in range(1, len(pts) - 1):
    v1 = pts[i] - pts[i - 1]
    v2 = pts[i + 1] - pts[i]
    if float(np.dot(v1, v2)) < 0.0:
      fixed.add(i)
  return fixed


def compute_curvatures(pts: np.ndarray, fixed_indices: set[int]) -> np.ndarray:
  curvatures: list[float] = []
  for i in range(1, len(pts) - 1):
    if i in fixed_indices:
      continue
    v1 = pts[i] - pts[i - 1]
    v2 = pts[i + 1] - pts[i]
    n1, n2 = float(np.linalg.norm(v1)), float(np.linalg.norm(v2))
    if n1 > 1e-6 and n2 > 1e-6:
      cos_phi = float(np.clip(np.dot(v1, v2) / (n1 * n2), -1.0, 1.0))
      curvatures.append(math.acos(cos_phi) / n1)
  return np.array(curvatures, dtype=float)


@st.cache_data
def smooth_path_cg(
    raw_path_tuple: tuple[tuple[float, float, float], ...],
    rho_v: np.ndarray,
    d_obs: np.ndarray,
    w_rho: float,
    w_obs: float,
    w_k: float,
    w_s: float,
    d_safe: float = 2.0,
) -> tuple[np.ndarray, list[int], int]:
  pts0 = np.array([[p[0], p[1]] for p in raw_path_tuple], dtype=float)
  fixed = detect_cusps(pts0)
  free_idx = [i for i in range(len(pts0)) if i not in fixed]
  k_max = math.tan(0.6) / WHEELBASE

  def objective(flat_free: np.ndarray) -> float:
    pts = pts0.copy()
    pts[free_idx] = flat_free.reshape(-1, 2)
    xs, ys = pts[:, 0], pts[:, 1]
    rho_vals = map_coordinates(rho_v, [xs, ys], order=1, mode="nearest")
    obs_vals = map_coordinates(d_obs, [xs, ys], order=1, mode="nearest")

    j_vor = w_rho * float(np.sum(rho_vals))
    obs_pen = np.maximum(0.0, d_safe - obs_vals)
    j_obs = w_obs * float(np.sum(obs_pen**2))

    j_smooth = 0.0
    j_curv = 0.0
    for i in range(1, len(pts) - 1):
      if i in fixed:
        continue
      v1 = pts[i] - pts[i - 1]
      v2 = pts[i + 1] - pts[i]
      j_smooth += float(np.sum((v2 - v1) ** 2))
      n1, n2 = float(np.linalg.norm(v1)), float(np.linalg.norm(v2))
      if n1 > 1e-6 and n2 > 1e-6:
        cos_phi = float(np.clip(np.dot(v1, v2) / (n1 * n2), -1.0, 1.0))
        kappa = math.acos(cos_phi) / n1
        if kappa > k_max:
          j_curv += (kappa - k_max) ** 2

    return j_vor + j_obs + w_s * j_smooth + w_k * j_curv

  x0 = pts0[free_idx].flatten()
  res = minimize(
      objective, x0, method="CG", options={"maxiter": 150, "gtol": 2e-3}
  )
  smoothed = pts0.copy()
  smoothed[free_idx] = res.x.reshape(-1, 2)
  return smoothed, sorted(fixed), int(res.nit)


# ==========================================
# UTILITAIRES DE DESSIN DU VÉHICULE
# ==========================================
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
# EN-TÊTE PRINCIPAL (HERO BANNER)
# ==========================================
st.markdown(
    """
    <div class="hero-box">
        <p class="hero-title">🚗 Hybrid A* — Planification de Trajectoires pour Véhicules Autonomes</p>
        <p class="hero-sub">
            Implémentation complète de <b>Dolgov et al. (AAAI 2008)</b> : Modèle Bicyclette • 3 Cercles •
            Dijkstra 2D • Champ de Voronoi • Gradient Conjugué • Reeds-Shepp<br>
            <i>Master SDA — Université Cadi Ayyad (FPS & EST-Safi) | Mohammed-Ali Ineflas & Raïhana Bensatra | Encadré par Pr. Jamal Bakkas</i>
        </p>
    </div>
    """,
    unsafe_allow_html=True,
)

# ==========================================
# NAVIGATION RAPIDE DANS LA SIDEBAR
# (Exécute UNIQUEMENT la page sélectionnée !)
# ==========================================
with st.sidebar:
  st.header("🧭 Navigation")
  page = st.radio(
      "Choisir une section :",
      [
          "📊 Vue d'ensemble",
          "🎮 Simulateur Live",
          "🌊 Voronoi & Lissage (CG)",
          "🖼️ Galerie des 5 Expériences",
      ],
      label_visibility="collapsed",
  )
  st.divider()
  st.header("📌 À propos du projet")
  st.markdown(
      """
      - **Papier :** Dolgov et al. (AAAI 2008)
      - **Module :** Introduction to Artificial Intelligence
      - **Stack :** Python, `uv`, NumPy, SciPy, Matplotlib, Streamlit
      - **Code source :** [GitHub Repo](https://github.com/Mohammed-Ali-Ineflas/hybrid-astar)
      """
  )

grid = create_map()
goal_default = (25.0, 7.5, math.pi)
holo_h = compute_holonomic_heuristic((goal_default[0], goal_default[1]), grid)

# ------------------------------------------
# PAGE 1 : VUE D'ENSEMBLE & KPIs
# ------------------------------------------
if page == "📊 Vue d'ensemble":
  c1, c2, c3, c4 = st.columns(4)
  c1.metric("Nœuds explorés (RS)", "42", "-98.3 % vs 2 505")
  c2.metric("Temps de calcul (RS)", "15 ms", "×19.6 plus rapide")
  c3.metric("Courbure moyenne (CG)", "0.105 rad/m", "-40.1 % vs brut")
  c4.metric("Précision finale", "0.00° / 0.00 m", "0 collision")

  st.divider()
  col_left, col_right = st.columns([1.25, 1.0])

  with col_left:
    st.subheader("Animation Live : Hybrid A* + Reeds-Shepp (Exp. 5)")
    gif_rs = os.path.join("results", "hybrid_astar_reeds_shepp.gif")
    gif_base = os.path.join("results", "hybrid_astar_parking.gif")
    if os.path.exists(gif_rs):
      st.image(
          gif_rs,
          caption="Convergence exacte (180.0°) via Analytic Expansion Reeds-Shepp (L+R-L-)",
          use_container_width=True,
      )
    elif os.path.exists(gif_base):
      st.image(
          gif_base,
          caption="Simulation Hybrid A* (Exp. 3)",
          use_container_width=True,
      )
    else:
      st.warning(
          "Aucun GIF trouvé dans `results/`. Lancez `uv run exp5_reeds_shepp.py`."
      )

  with col_right:
    st.subheader("Synthèse des 5 Expérimentations")
    st.markdown(
        """
        | Exp. | Composante | Résultat clé |
        | :--- | :--- | :--- |
        | **Exp. 1** | A* vs Hybrid A* (3 cercles) | **-42,8 %** nœuds (4 000 → 2 288), **0 collision** |
        | **Exp. 2** | Ablation Heuristique | **-11,5 %** nœuds, **-18,2 %** temps (Dijkstra 2D) |
        | **Exp. 3** | Discrétisation & Animation | Échec à `0.08 rad` (< 15°) → prouve l'intérêt de RS |
        | **Exp. 4** | Voronoi + Gradient Conjugué | Courbure **-40,1 %**, distance obstacles **+10,6 %** |
        | **Exp. 5** | Reeds-Shepp (`L+R-L-`) | **42 nœuds (-98,3 %)**, **15 ms**, erreur **0,00°** |
        """
    )
    st.success(
        "L'intégralité du pipeline théorique de Dolgov et al. (2008) est implémentée "
        "et validée expérimentalement dans ce dépôt."
    )

# ------------------------------------------
# PAGE 2 : SIMULATEUR INTERACTIF LIVE
# ------------------------------------------
elif page == "🎮 Simulateur Live":
  st.subheader("🎮 Bac à sable interactif — Testez Hybrid A* en temps réel")
  col_ctrl, col_plot = st.columns([1.0, 2.2])

  with col_ctrl:
    st.markdown("**Configuration de l'algorithme**")
    use_rs = st.toggle("Activer Analytic Expansions (Reeds-Shepp)", value=True)
    use_holo = st.toggle(
        "Heuristique Holonomic-with-obstacles (Dijkstra 2D)", value=True
    )
    show_classic = st.checkbox("Superposer A* Classique (2D)", value=False)
    show_explored = st.checkbox("Afficher les nœuds explorés", value=True)

    st.markdown("**Position de départ & Cinématique**")
    sx = st.slider("Départ X (m)", 2.0, 8.0, 4.0, 0.5)
    sy = st.slider("Départ Y (m)", 2.0, 17.0, 4.0, 0.5)
    stheta_deg = st.slider("Orientation initiale θ (°)", -90, 90, 0, 15)
    max_steer = st.slider("Braquage max δ_max (rad)", 0.40, 0.75, 0.60, 0.05)
    rev_pen = st.slider("Pénalité marche arrière", 1.0, 5.0, 2.0, 0.5)
    sw_pen = st.slider("Pénalité changement de sens", 0.0, 10.0, 5.0, 1.0)

  start_pose = (sx, sy, math.radians(stheta_deg))

  with col_plot:
    if is_collision(*start_pose, grid):
      st.error(
          "La position de départ choisie est en collision avec un obstacle ! Déplacez X ou Y."
      )
    else:
      base_path, rs_seg, explored_xy, n_nodes, rs_word, elapsed_ms = (
          run_hybrid_astar(
              start_pose,
              goal_default,
              grid,
              holo_h,
              use_holo=use_holo,
              use_reeds_shepp=use_rs,
              max_steer=max_steer,
              rev_penalty=rev_pen,
              switch_penalty=sw_pen,
          )
      )

      if base_path is None:
        st.error(
            f"Aucun chemin trouvé après {n_nodes} nœuds ({elapsed_ms:.0f} ms). Essayez d'activer Dijkstra 2D ou Reeds-Shepp."
        )
      else:
        end_pose = rs_seg[-1] if rs_seg else base_path[-1]
        err_pos = math.hypot(
            end_pose[0] - goal_default[0], end_pose[1] - goal_default[1]
        )
        err_ang = math.degrees(
            abs(normalize_angle(end_pose[2] - goal_default[2]))
        )

        m1, m2, m3, m4 = st.columns(4)
        m1.metric("Nœuds explorés", f"{n_nodes}")
        m2.metric("Temps de calcul", f"{elapsed_ms:.1f} ms")
        m3.metric("Erreur pos / angle", f"{err_pos:.2f} m / {err_ang:.1f}°")
        m4.metric("Mot Reeds-Shepp", rs_word)

        fig, ax = plt.subplots(figsize=(10, 6))
        ax.imshow(grid.T, origin="lower", cmap="Greys", alpha=0.85)

        if show_explored and explored_xy:
          ex = [p[0] for p in explored_xy]
          ey = [p[1] for p in explored_xy]
          ax.scatter(
              ex,
              ey,
              s=10,
              c="orange",
              alpha=0.35,
              label=f"Nœuds explorés ({n_nodes})",
          )

        if show_classic:
          a_path, a_nodes = classic_astar(
              (sx, sy), (goal_default[0], goal_default[1]), grid
          )
          if a_path:
            ax.plot(
                [p[0] for p in a_path],
                [p[1] for p in a_path],
                "r--",
                linewidth=2.0,
                label=f"A* Classique 2D ({a_nodes} nœuds)",
            )

        ax.add_patch(
            patches.Polygon(
                get_car_polygon(*goal_default),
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
            [p[0] for p in base_path],
            [p[1] for p in base_path],
            "b-",
            linewidth=2.5,
            label="Hybrid A*",
        )
        if rs_seg:
          ax.plot(
              [p[0] for p in rs_seg],
              [p[1] for p in rs_seg],
              color="#10B981",
              linewidth=3.0,
              label=f"Reeds-Shepp ({rs_word})",
          )
          ax.scatter(
              [rs_seg[0][0]],
              [rs_seg[0][1]],
              c="red",
              s=65,
              zorder=5,
              edgecolor="black",
              label="Connexion RS",
          )

        ax.add_patch(
            patches.Polygon(
                get_car_polygon(*start_pose),
                closed=True,
                edgecolor="green",
                facecolor="lightgreen",
                alpha=0.7,
                label="Départ",
            )
        )
        ax.add_patch(
            patches.Polygon(
                get_car_polygon(*end_pose),
                closed=True,
                edgecolor="navy",
                facecolor="royalblue",
                alpha=0.9,
                label="Arrivée",
            )
        )
        ax.add_patch(
            patches.Polygon(
                get_front_bar(*end_pose),
                closed=True,
                facecolor="yellow",
                edgecolor="orange",
            )
        )
        ax.set_title("Résultat de la simulation interactive")
        ax.set_xlabel("X (mètres)")
        ax.set_ylabel("Y (mètres)")
        ax.legend(loc="upper left", fontsize=8.5)
        ax.grid(True, alpha=0.25)
        st.pyplot(fig)
        plt.close(fig)

# ------------------------------------------
# PAGE 3 : VORONOI & LISSAGE GRADIENT CONJUGUÉ
# ------------------------------------------
elif page == "🌊 Voronoi & Lissage (CG)":
  st.subheader(
      "🌊 Champ de Potentiel de Voronoi (Éq. 1) & Lissage par Gradient Conjugué"
  )

  with st.form("cg_form"):
    c_v1, c_v2, c_v3, c_v4 = st.columns(4)
    w_rho = c_v1.slider("Poids Voronoi (w_ρ)", 0.0, 5.0, 2.0, 0.5)
    w_obs = c_v2.slider("Poids Obstacle (w_o)", 0.0, 10.0, 5.0, 1.0)
    w_k = c_v3.slider("Poids Courbure (w_κ)", 0.0, 20.0, 10.0, 2.0)
    w_s = c_v4.slider("Poids Lissage (w_s)", 0.5, 10.0, 4.0, 0.5)
    st.form_submit_button("⚡ Appliquer le lissage (Gradient Conjugué)")

  rho_v, d_obs, gvd = compute_voronoi_field(grid)
  raw_path_v, _, _, _, _, _ = run_hybrid_astar(
      (4.0, 4.0, 0.0), goal_default, grid, holo_h, use_reeds_shepp=False
  )

  if raw_path_v is not None:
    raw_pts = np.array([[p[0], p[1]] for p in raw_path_v], dtype=float)
    with st.spinner("Optimisation par Gradient Conjugué en cours..."):
      smooth_pts, fixed_list, nit = smooth_path_cg(
          tuple(raw_path_v),
          rho_v,
          d_obs,
          w_rho=w_rho,
          w_obs=w_obs,
          w_k=w_k,
          w_s=w_s,
      )
    fixed = set(fixed_list)
    curv_raw = compute_curvatures(raw_pts, fixed)
    curv_smooth = compute_curvatures(smooth_pts, fixed)
    obs_raw = map_coordinates(
        d_obs, [raw_pts[:, 0], raw_pts[:, 1]], order=1, mode="nearest"
    )
    obs_smooth = map_coordinates(
        d_obs, [smooth_pts[:, 0], smooth_pts[:, 1]], order=1, mode="nearest"
    )

    k1, k2, k3, k4 = st.columns(4)
    k1.metric("Itérations CG", f"{nit}")
    delta_curv = (1.0 - curv_smooth.mean() / curv_raw.mean()) * 100.0
    k2.metric(
        "Courbure moyenne",
        f"{curv_smooth.mean():.3f} rad/m",
        f"{-delta_curv:+.1f} %",
        delta_color="inverse",
    )
    k3.metric(
        "Courbure max",
        f"{curv_smooth.max():.3f} rad/m",
        f"brut: {curv_raw.max():.3f}",
    )
    k4.metric(
        "Distance min obstacles",
        f"{obs_smooth.min():.2f} m",
        f"{obs_smooth.min() - obs_raw.min():+.2f} m",
    )

    fig_v, axes = plt.subplots(1, 2, figsize=(14, 5.5))
    im = axes[0].imshow(rho_v.T, origin="lower", cmap="inferno", vmin=0, vmax=1)
    axes[0].imshow(
        np.ma.masked_where(grid.T == 0, grid.T),
        origin="lower",
        cmap="Greys",
        vmin=0,
        vmax=1.2,
    )
    gy, gx = np.where(gvd.T)
    axes[0].scatter(gx, gy, s=8, c="cyan", alpha=0.7, label="Crêtes GVD")
    axes[0].set_title(r"Champ de Potentiel de Voronoi $\rho_V(x,y)$")
    axes[0].set_xlabel("X (m)")
    axes[0].set_ylabel("Y (m)")
    axes[0].legend(loc="upper right")
    plt.colorbar(im, ax=axes[0], fraction=0.046, pad=0.04)

    axes[1].imshow(grid.T, origin="lower", cmap="Greys", alpha=0.85)
    axes[1].plot(
        raw_pts[:, 0],
        raw_pts[:, 1],
        "r--",
        linewidth=2.0,
        alpha=0.8,
        label=f"Hybrid A* brut ({curv_raw.mean():.3f})",
    )
    axes[1].plot(
        smooth_pts[:, 0],
        smooth_pts[:, 1],
        "b-",
        linewidth=2.8,
        label=f"Après CG ({curv_smooth.mean():.3f})",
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
          label="Point de rebroussement",
      )
    axes[1].set_title("Lissage par Gradient Conjugué (Avant vs Après)")
    axes[1].set_xlabel("X (m)")
    axes[1].set_ylabel("Y (m)")
    axes[1].legend(loc="upper right")
    axes[1].grid(True, alpha=0.25)

    plt.tight_layout()
    st.pyplot(fig_v)
    plt.close(fig_v)

# ------------------------------------------
# PAGE 4 : GALERIE DES 5 EXPÉRIENCES
# ------------------------------------------
elif page == "🖼️ Galerie des 5 Expériences":
  st.subheader("🖼️ Galerie complète des résultats sauvegardés (`results/`)")
  gallery = [
      (
          "Expérience 1 — A* Classique vs Hybrid A* (Modèle 3 cercles)",
          "results/Figure_1.png",
          "A* génère un zig-zag non-drivable (104 nœuds). Le modèle 3 cercles élimine toute collision et réduit les nœuds explorés de 4 000 à 2 288 (-42,8 %).",
      ),
      (
          "Expérience 2 — Étude d'ablation sur l'heuristique",
          "results/Figure_2.png",
          "L'heuristique Holonomic-with-obstacles (Dijkstra 2D) évite l'impasse en U : 3 043 nœuds (296 ms) contre 3 438 nœuds (362 ms) pour l'Euclidienne seule.",
      ),
      (
          "Expérience 4 — Champ de Voronoi & Lissage par Gradient Conjugué",
          "results/figure4.png",
          "Convergence en 177 itérations : réduction de la courbure moyenne de 40,1 % (0.176 → 0.105 rad/m) et hausse de la marge obstacle (+10,6 %).",
      ),
      (
          "Expérience 5 — Analytic Expansions : Courbes de Reeds-Shepp",
          "results/figure_5.png",
          "Passage de 2 505 nœuds (295 ms, erreur 10.7°) à 42 nœuds (15 ms, erreur 0.00°) grâce à la courbe L+R-L-.",
      ),
  ]

  for idx, (title, path, desc) in enumerate(gallery):
    with st.expander(title, expanded=(idx == 0)):
      if os.path.exists(path):
        st.image(path, use_container_width=True)
        st.caption(desc)
      else:
        st.info(f"Image non trouvée : `{path}`")