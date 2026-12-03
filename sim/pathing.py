"""Swappable movement / pushing module for the simulator.

PLACEHOLDER rules (to be replaced by rules fitted to tracked trajectories, step 7):
  * Ground units cross the river only on a bridge: if the unit and its goal are on opposite
    sides of the river, it first walks to the bridge on its own lane (left if x < 9, else
    right), then to the goal.
  * Flying units go straight.
  * River jumpers (Dark Prince, JumpSpeed in the TOML) go straight across the river, at their
    normal speed, when their current target is a troop (user rule); otherwise they use the bridge.
  * Movement is a straight line at the unit's speed; it slides along tower footprints
    instead of entering them.
  * Pushing: overlapping ground units are separated, the lighter one moving more
    (mass-weighted). Buildings never move.

Interface the engine relies on:
    step(u, goal_xy, dt, world)   -> moves entity u (fields x, y, speed, flying) toward goal
    separate(units, world)        -> resolves overlaps in place
"""
import json
import math

import numpy as np

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent.parent))
from arena_map import walkable_grid  # noqa: E402

WALK = walkable_grid()

# Fitted movement (fit_pathing.py, from YOLO tracks of the footage; 2026-12-02). Per movement type a flow field of
# mean headings per tile, in the "attacking upward" frame (team 1 mirrored: row -> 32 - row). Used while a unit
# walks to a building / tower and is more than NEAR tiles from it; elsewhere the placeholder rules below apply.
FIT_FILE = Path(__file__).parent / "pathing_fit.json"
FIT = None
if FIT_FILE.exists():
    _f = json.loads(FIT_FILE.read_text())
    FIT = {ty: (np.array(e["fx"]), np.array(e["fy"]), np.array(e["n"]) >= _f["min_n"]) for ty, e in _f["types"].items()}
USE_FIT = FIT is not None
FIT_TYPES = None  # None = all fitted types; else a set of move_type() names that use the field
NEAR = 2.5


def move_type(u):
    return ("buildings-only" if u.s.get("buildings_only") else "any-target") + (", air" if u.flying else ", ground")


def fitted_heading(u, goal):
    """Unit heading from the fitted field, or None (no fit / not walking to a building / near the goal / no data)."""
    if not USE_FIT or u.building:
        return None
    t = getattr(u, "target", None)
    if t is None or not (t.building or t.tower) or math.hypot(goal[0] - u.x, goal[1] - u.y) < NEAR:
        return None
    mt = move_type(u)
    f = FIT.get(mt) if FIT_TYPES is None or mt in FIT_TYPES else None
    if f is None:
        return None
    my = u.y if u.team == 0 else 32 - u.y
    c, r = int(u.x), int(my)
    if not (0 <= r < 32 and 0 <= c < 18) or not f[2][r, c]:
        return None
    hx, hy = f[0][r, c], f[1][r, c]
    return hx, (hy if u.team == 0 else -hy)
BRIDGES = [(3.5, 16.0), (14.5, 16.0)]
RIVER = (15.0, 17.0)


def side(y):
    return 0 if y >= RIVER[1] else (1 if y <= RIVER[0] else -1)  # 0 = our half, 1 = enemy half, -1 = river


def blocked(x, y, river_ok=False):
    c, r = int(x), int(y)
    if c < 0 or c >= 18 or r < 0 or r >= 32:
        return True
    if river_ok and RIVER[0] <= r < RIVER[1]:
        return False
    return WALK[r, c] == 0


def jumping(u):
    t = getattr(u, "target", None)
    return bool(u.s.get("jumps_river")) and t is not None and not t.building and not t.flying


def waypoint(u, goal):
    if u.flying or jumping(u):
        return goal
    gx, gy = goal
    if side(u.y) == side(gy) and side(u.y) != -1:
        return goal
    if side(u.y) == -1 and blocked(u.x, u.y):  # in the water (a jumper whose target changed): nearest bank toward goal
        return (u.x, RIVER[0] - 0.6 if gy < u.y else RIVER[1] + 0.6)
    if side(u.y) == -1:  # on the bridge: keep walking across along it
        bx = BRIDGES[0][0] if u.x < 9 else BRIDGES[1][0]
        return (bx, gy if abs(gy - u.y) < 1.5 else (RIVER[0] - 0.6 if gy < u.y else RIVER[1] + 0.6))
    bx = BRIDGES[0][0] if u.x < 9 else BRIDGES[1][0]
    by = RIVER[1] + 0.3 if u.y > gy else RIVER[0] - 0.3
    if abs(u.x - bx) < 0.4 and abs(u.y - by) < 0.4:
        return (bx, RIVER[0] - 0.3 if u.y > gy else RIVER[1] + 0.3)
    return (bx, by)


def step(u, goal, dt, world):
    h = fitted_heading(u, goal)
    if h is not None:
        s = u.speed * u.slow_factor() * dt
        nx, ny = u.x + h[0] * s, u.y + h[1] * s
        if u.flying or not blocked(nx, ny):
            u.x, u.y = nx, ny
            return
    tx, ty = waypoint(u, goal)
    dx, dy = tx - u.x, ty - u.y
    d = math.hypot(dx, dy)
    if d < 1e-6:
        return
    s = min(d, u.speed * u.slow_factor() * dt)
    nx, ny = u.x + dx / d * s, u.y + dy / d * s
    rv = jumping(u) or blocked(u.x, u.y)  # jumping, or already in the water and leaving it
    if u.flying or not blocked(nx, ny, rv):
        u.x, u.y = nx, ny
    elif not blocked(nx, u.y, rv):
        u.x = nx
    elif not blocked(u.x, ny, rv):
        u.y = ny


def separate(units, world):
    ground = [u for u in units if u.alive and not u.flying]
    n = len(ground)
    if n < 2:
        return
    xs = np.array([u.x for u in ground]); ys = np.array([u.y for u in ground])
    rs = np.array([u.radius for u in ground]); ms = np.array([u.mass if not u.building else 1e9 for u in ground])
    dx = xs[:, None] - xs[None, :]; dy = ys[:, None] - ys[None, :]
    d = np.hypot(dx, dy) + 1e-6
    overlap = rs[:, None] + rs[None, :] - d
    np.fill_diagonal(overlap, 0)
    i, j = np.nonzero(np.triu(overlap > 0))
    for a, b in zip(i, j):
        ua, ub = ground[a], ground[b]
        if ua.building and ub.building:
            continue
        o = overlap[a, b]
        wa = ms[b] / (ms[a] + ms[b]); wb = 1 - wa
        ux, uy = dx[a, b] / d[a, b], dy[a, b] / d[a, b]
        for u, w, sgn in ((ua, wa, 1), (ub, wb, -1)):
            if u.building:
                continue
            nx, ny = u.x + sgn * ux * o * w, u.y + sgn * uy * o * w
            if not blocked(nx, ny):
                u.x, u.y = nx, ny
