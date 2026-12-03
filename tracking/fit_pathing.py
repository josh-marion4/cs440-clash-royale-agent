"""Fit unit movement from the YOLO tracks of the footage (tracks/yolo_*.json, track_yolo.py), 2026-12-02.

    .venv/bin/python -I tracking/fit_pathing.py fit    -> sim/pathing_fit.json (+ report/pathing_fit.png)
    .venv/bin/python -I tracking/fit_pathing.py gate   -> report/pathing_gate.png + mean deviation, placeholder vs fitted

Four movement types (user): {buildings-only, any-target} x {ground, air}. Positions are tiles with the red team
mirrored (row -> 32 - row; the engine mirrors team 1 the same way), so every unit "attacks upward".

fit, per type:
  * flow field: mean unit heading per tile (32 x 18) from FREE-WALKING steps: speed within 0.5-1.6x the type's
    cruising speed, and (any-target types) no enemy track within 5.5 tiles at that moment; 3x3 count-weighted
    smoothing; tiles with < MIN_N samples are left empty (the sim falls back to its placeholder rules there)
  * bridge choice (ground): share of river crossings on the left/right bridge by deploy column
  * straightness (air): net displacement / path length
  * sight estimate (any-target ground): distance to the nearest enemy when a unit turns > 45 deg towards it
gate: every free-walking real track (>= 3 s) is re-simulated alone (towers passive) from its first position, once
with the placeholder movement and once with the fitted field; mean distance to the real path at matched times.
"""
import argparse
import json
import math
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "vision"), str(ROOT / "tracking"), str(ROOT / "rl")]  # run from anywhere
from analyze_movement import TYPES, load  # noqa: E402

MIN_N = 5
SIGHT = 5.5
BRIDGE_COLS = [(2, 5), (13, 16)]
VCLS_SIM = {"giant": "Giant", "elixir_golem": "ElixirGolem1", "golemite": "ElixirGolem2", "elixir_blob": "ElixirGolem4",
            "snowman": "IceGolemite", "balloon": "Balloon", "black_knight": "DarkPrince", "witch": "Witch",
            "dark_witch": "DarkWitch", "electro_wizard": "ElectroWizard", "firecracker_dl": "Firecracker",
            "skeleton": "Skeleton", "ice_spirits": "IceSpirits", "bats": "Bat"}


def type_of(cls):
    return next((n for n, cs in TYPES.items() if cls in cs), None)


def mirrored(t):
    c, r = np.array(t["col"], float), np.array(t["row"], float)
    return np.array(t["t"], float), c, (32 - r if t["team"] == "red" else r)


def free_steps(tracks):
    """Yield (type, track, i) for free-walking steps i -> i+1."""
    by_match = {}
    for t in tracks:
        by_match.setdefault((t["id"][:2], t["match"]), []).append(t)
    speeds = {n: [] for n in TYPES}
    for t in tracks:
        ty = type_of(t["cls"])
        if ty and len(t["t"]) >= 3:
            ts, c, r = mirrored(t)
            v = np.hypot(np.diff(c), np.diff(r)) / np.maximum(1e-3, np.diff(ts))
            speeds[ty] += [x for x in v if 0.3 < x < 4]
    cruise = {n: (float(np.median(v)) if v else 1.0) for n, v in speeds.items()}
    out = []
    for key, ts_ in by_match.items():
        for t in ts_:
            ty = type_of(t["cls"])
            if not ty or len(t["t"]) < 3:
                continue
            enemies = [e for e in ts_ if e["team"] and e["team"] != t["team"]]
            tt, c, r = mirrored(t)
            rc, rr = np.array(t["col"]), np.array(t["row"])  # unmirrored, for enemy distances
            for i in range(len(tt) - 1):
                dt = tt[i + 1] - tt[i]
                if dt <= 0 or dt > 0.5:
                    continue
                v = math.hypot(c[i + 1] - c[i], r[i + 1] - r[i]) / dt
                if not (0.5 * cruise[ty] <= v <= 1.6 * cruise[ty]):
                    continue
                if ty.startswith("any-target"):
                    near = False
                    for e in enemies:
                        j = np.searchsorted(e["t"], tt[i])
                        if j < len(e["t"]) and abs(e["t"][j] - tt[i]) < 0.25 and \
                                math.hypot(e["col"][j] - rc[i], e["row"][j] - rr[i]) < SIGHT:
                            near = True
                            break
                    if near:
                        continue
                out.append((ty, c[i], r[i], (c[i + 1] - c[i]) / (v * dt), (r[i + 1] - r[i]) / (v * dt)))
    return out, cruise


def cmd_fit(a):
    tracks = load()
    steps, cruise = free_steps(tracks)
    fit = {"min_n": MIN_N, "types": {}}
    for ty in TYPES:
        S = np.zeros((32, 18, 2)); N = np.zeros((32, 18))
        for t_, c, r, ux, uy in steps:
            if t_ == ty and 0 <= int(r) < 32 and 0 <= int(c) < 18:
                S[int(r), int(c)] += (ux, uy); N[int(r), int(c)] += 1
        Sp = np.pad(S, ((1, 1), (1, 1), (0, 0))); Np = np.pad(N, 1)  # 3x3 count-weighted smoothing
        S2 = sum(Sp[1 + dr:33 + dr, 1 + dc:19 + dc] for dr in (-1, 0, 1) for dc in (-1, 0, 1))
        N2 = sum(Np[1 + dr:33 + dr, 1 + dc:19 + dc] for dr in (-1, 0, 1) for dc in (-1, 0, 1))
        F = S2 / np.maximum(1, N2)[..., None]
        nrm = np.linalg.norm(F, axis=2, keepdims=True)
        F = np.where(nrm > 1e-6, F / np.maximum(nrm, 1e-6), 0)
        F[N2 < MIN_N] = 0
        entry = dict(cruise=round(cruise[ty], 3), steps=int(N.sum()), tiles=int((N2 >= MIN_N).sum()),
                     fx=np.round(F[..., 0], 3).tolist(), fy=np.round(F[..., 1], 3).tolist(), n=N2.astype(int).tolist())
        fit["types"][ty] = entry
    # bridge choice / straightness / sight estimate
    br = {"left_deploy": [0, 0], "right_deploy": [0, 0]}  # [crossed left bridge, crossed right bridge]
    straight = {ty: [] for ty in TYPES}
    turn_d = []
    for t in tracks:
        ty = type_of(t["cls"])
        if not ty or len(t["t"]) < 5:
            continue
        ts, c, r = mirrored(t)
        if "ground" in ty:
            for i in range(1, len(r)):
                if (r[i - 1] - 16) * (r[i] - 16) < 0:
                    side = "left_deploy" if c[0] < 9 else "right_deploy"
                    br[side][0 if c[i] < 9 else 1] += 1
                    break
        if ts[-1] - ts[0] >= 3:
            path = np.hypot(np.diff(c), np.diff(r)).sum()
            if path > 2:
                straight[ty].append(float(np.hypot(c[-1] - c[0], r[-1] - r[0]) / path))
    fit["bridge"] = br
    fit["straightness"] = {ty: (round(float(np.median(v)), 3) if v else None) for ty, v in straight.items()}
    (ROOT / "sim/pathing_fit.json").write_text(json.dumps(fit))
    summary = {ty: dict(cruise=e["cruise"], steps=e["steps"], tiles=e["tiles"]) for ty, e in fit["types"].items()}
    print(json.dumps(dict(types=summary, bridge=br, straightness=fit["straightness"]), indent=1))
    draw_fields(fit)


def draw_fields(fit):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, axs = plt.subplots(1, 4, figsize=(13, 6.2), sharey=True)
    for ax, (ty, e) in zip(axs, fit["types"].items()):
        F = np.stack([np.array(e["fx"]), np.array(e["fy"])], 2); N = np.array(e["n"])
        rr, cc = np.nonzero(N >= MIN_N)
        ax.quiver(cc + 0.5, rr + 0.5, F[rr, cc, 0], F[rr, cc, 1], angles="xy", scale_units="xy", scale=1.3,
                  color="#257de0", width=0.006)
        ax.set_xlim(0, 18); ax.set_ylim(32, 0); ax.set_aspect("equal")
        ax.axhspan(15, 17, color="#9dc8f7", alpha=0.5)
        for a_, b_ in BRIDGE_COLS:
            ax.axvspan(a_, b_, ymin=(32 - 17) / 32, ymax=(32 - 15) / 32, color="#b08a5a", alpha=0.6)
        ax.set_title(f"{ty}\n{e['tiles']} tiles fitted, cruise {e['cruise']} tiles/s", fontsize=9, loc="left")
        ax.set_xlabel("column")
    axs[0].set_ylabel("row (attacking upward)")
    fig.suptitle("Fitted movement flow fields (mean heading per tile, free-walking steps from footage tracks)",
                 fontsize=10, x=0.01, ha="left")
    fig.tight_layout(); fig.savefig(ROOT / "report/pathing_fit.png", dpi=150); plt.close(fig)


def simulate(track, fitted, n_max=200):
    """Re-simulate one real track alone (towers passive), from its first position, for the same duration."""
    import sim.pathing as P
    from sim.engine import DT, Game
    P.USE_FIT = fitted
    ts, c, r = mirrored(track)
    g = Game(seed=0)
    g.units = [u for u in g.units if u.tower]
    for u in g.units:
        u.active = False; u.s = dict(u.s, damage=0, range=0.0)
    u = g.spawn(VCLS_SIM[track["cls"]], 0, float(c[0]), float(r[0]), deploy=0.0)
    u.hp = u.max_hp = 1e9
    sim_t, out = 0.0, []
    k = 0
    while sim_t <= ts[-1] - ts[0] + 1e-6 and k < len(ts):
        while k < len(ts) and ts[k] - ts[0] <= sim_t + 1e-6:
            out.append(math.hypot(u.x - c[k], u.y - r[k])); k += 1
        g.step(); sim_t += DT
    return float(np.mean(out)) if out else None


def cmd_gate(a):
    tracks = [t for t in load() if type_of(t["cls"]) and t["cls"] in VCLS_SIM and len(t["t"]) >= 15
              and t["t"][-1] - t["t"][0] >= 3]
    res = {ty: {"placeholder": [], "fitted": []} for ty in TYPES}
    for t in tracks[:: max(1, len(tracks) // 400)]:
        ty = type_of(t["cls"])
        for mode in ("placeholder", "fitted"):
            d = simulate(t, mode == "fitted")
            if d is not None:
                res[ty][mode].append(d)
    out = {ty: {m: (round(float(np.mean(v)), 2) if v else None) for m, v in d.items()} | {"n": len(d["fitted"])}
           for ty, d in res.items()}
    (ROOT / "tracks/pathing_gate.json").write_text(json.dumps(out, indent=1))
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("cmd", choices=["fit", "gate"])
    a = p.parse_args()
    {"fit": cmd_fit, "gate": cmd_gate}[a.cmd](a)
