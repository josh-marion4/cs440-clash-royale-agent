"""Step 6/7: measure what the simulator assumes, from the badge tracks (track_badges.py).

    python -I tracking/analyze_tracks.py classify [--min-len 2.0] [--procs 8]   # Fitter on track crops -> tracks/classes.json
    python -I tracking/analyze_tracks.py speeds                                   # tracks/speeds.png + speeds.json
    python -I tracking/analyze_tracks.py plays                                    # tracks/plays.json + plays.png

speeds : cruising speed of each track (tiles/s, arena_map tile units) = median speed over 1 s
         windows where the unit moves steadily in one direction. Histogram per team, with the
         sim's per-unit speeds (Speed/60) marked; per class when classes.json exists.
         Also horizontal vs vertical speed of the same tracks (checks the px->tile scales).
plays  : card placements = clusters of new tracks (same team, within 0.6 s and 2.5 tiles) born
         in that team's deploy area, not right after a same-team unit vanished there (death
         spawns) - the opponent's real placement habits, for fitting sim/bot.py.
"""
import argparse
import json
import sys
from collections import Counter
from multiprocessing import Pool
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "vision"), str(ROOT / "tracking"), str(ROOT / "rl")]  # run from anywhere
TR = ROOT / "tracks"
CARDS = json.loads((ROOT / "sim" / "cards.json").read_text())
SIM_SPEED = {v: CARDS["units"][k]["speed"] for k, v in CARDS["vision_class"].items() if v and k in CARDS["units"]}
FLYING = set(json.loads((ROOT / "flying.json").read_text()))


def load():
    out = []
    for vid in "AB":
        f = TR / f"{vid}.json"
        if f.exists():
            d = json.loads(f.read_text())
            for x in d["tracks"]:
                x["video"] = vid
                x["match_t0"] = d["matches"][x["match"]][0] if x["match"] >= 0 else None
            out += d["tracks"]
    cls = json.loads((TR / "classes.json").read_text()) if (TR / "classes.json").exists() else {}
    for x in out:
        x["cls"] = cls.get(x["id"], {}).get("cls")
        x["margin"] = cls.get(x["id"], {}).get("margin")
    return out


# --- classify ------------------------------------------------------------------
_FIT = _BG = None


def _fit_one(x):
    global _FIT, _BG
    from rv_common import Fitter, TEAM_CLASSES
    cv2.setNumThreads(1)
    if _FIT is None:
        _FIT = Fitter(n_crops=8)
        _BG = cv2.imread(str(ROOT / "arena_bg.png"))
    crop = cv2.imread(str(TR / x["crop"]))
    fr = _BG.copy()
    x0, y0 = x["crop_origin"]
    fr[y0:y0 + crop.shape[0], x0:x0 + crop.shape[1]] = crop
    bx, by = x0 + x["crop_badge"][0], y0 + x["crop_badge"][1]
    r = _FIT.fit(fr, bx, by, TEAM_CLASSES[x["team"]], x["team"] == "red", rel_scales=(0.94, 1.06))
    if not r:
        return x["id"], None
    m = (r[0][0] - r[1][0]) / max(1.0, abs(r[0][0])) if len(r) > 1 else 1.0
    return x["id"], dict(cls=r[0][1], runner=r[1][1] if len(r) > 1 else None, margin=round(m, 3), box=r[0][2],
                         badge=[bx, by])


def cmd_classify(a):
    trs = [x for x in load() if "crop" in x and x["t"][-1] - x["t"][0] >= a.min_len]
    print(f"fitting {len(trs)} tracks (>= {a.min_len} s)", flush=True)
    out = {}
    with Pool(a.procs) as pool:
        for i, (k, v) in enumerate(pool.imap_unordered(_fit_one, trs, chunksize=4)):
            if v:
                out[k] = v
            if i % 200 == 0:
                print(i, flush=True)
    (TR / "classes.json").write_text(json.dumps(out))
    print(Counter(v["cls"] for v in out.values()).most_common())


# --- speeds --------------------------------------------------------------------
def cruise(x, win=10, min_cos=0.95):
    """Median speed (tiles/s) over steady straight 1 s windows; also |dcol|, |drow| rates."""
    t, c, r = np.array(x["t"]), np.array(x["col"]), np.array(x["row"])
    if len(t) < win + 1:
        return None
    sp, hx, vy = [], [], []
    for i in range(0, len(t) - win):
        j = i + win
        dt = t[j] - t[i]
        if dt > 1.25 * win / 10:      # gaps (missed frames) in the window
            continue
        h = (i + j) // 2
        a = np.array([c[h] - c[i], r[h] - r[i]]); b = np.array([c[j] - c[h], r[j] - r[h]])
        na, nb = np.linalg.norm(a), np.linalg.norm(b)
        if na < 0.15 or nb < 0.15 or a @ b / (na * nb) < min_cos:
            continue
        sp.append(np.hypot(c[j] - c[i], r[j] - r[i]) / dt)
        hx.append(abs(c[j] - c[i]) / dt); vy.append(abs(r[j] - r[i]) / dt)
    if len(sp) < 3:
        return None
    sp = np.array(sp)
    # mostly-horizontal / mostly-vertical windows separately
    hx, vy = np.array(hx), np.array(vy)
    return dict(speed=float(np.median(sp)), n=len(sp),
                horiz=float(np.median(sp[hx > 2 * vy])) if (hx > 2 * vy).sum() >= 3 else None,
                vert=float(np.median(sp[vy > 2 * hx])) if (vy > 2 * hx).sum() >= 3 else None)


def cmd_speeds(a):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    trs = load()
    rows = []
    for x in trs:
        s = cruise(x)
        if s:
            rows.append(dict(id=x["id"], team=x["team"], cls=x["cls"], margin=x["margin"], **s))
    (TR / "speeds.json").write_text(json.dumps(rows, indent=0))
    tiers = sorted(set(SIM_SPEED.values()) - {0.0})
    fig, axs = plt.subplots(1, 2, figsize=(12, 4), sharey=True)
    for ax, team in zip(axs, ("red", "blue")):
        v = [r["speed"] for r in rows if r["team"] == team]
        ax.hist(v, bins=np.arange(0, 3.01, 0.05), color="tab:red" if team == "red" else "tab:blue", alpha=0.8)
        for s in tiers:
            ax.axvline(s, color="k", ls="--", lw=1)
        ax.set_title(f"{'enemy' if team == 'red' else 'our'} tracks (n={len(v)}): cruising speed; dashed = sim Speed/60 tiers")
        ax.set_xlabel("tiles / s")
    axs[0].set_ylabel("tracks")
    fig.tight_layout(); fig.savefig(TR / "speeds.png", dpi=120)
    print(TR / "speeds.png")
    # direction check
    h = [r["horiz"] for r in rows if r["horiz"]]; v = [r["vert"] for r in rows if r["vert"]]
    both = [(r["horiz"], r["vert"]) for r in rows if r["horiz"] and r["vert"]]
    print(f"horizontal windows median {np.median(h):.2f} (n={len(h)}), vertical {np.median(v):.2f} (n={len(v)}); "
          f"same-track ratio h/v median {np.median([a / b for a, b in both]) if both else float('nan'):.2f} (n={len(both)})")
    if any(r["cls"] for r in rows):
        print(f"{'class':24s} {'n':>4s} {'median':>7s} {'IQR':>12s} {'sim':>5s}")
        for c in sorted({r["cls"] for r in rows if r["cls"]}):
            v = np.array([r["speed"] for r in rows if r["cls"] == c and (r["margin"] or 0) >= 0.15])
            if len(v):
                q1, q3 = np.percentile(v, [25, 75])
                print(f"{c:24s} {len(v):4d} {np.median(v):7.2f} {q1:5.2f}-{q3:5.2f} {SIM_SPEED.get(c, float('nan')):5.2f}")


# --- plays ---------------------------------------------------------------------
def cmd_plays(a):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from arena_map import placeable_grid
    trs = [x for x in load() if x["match"] >= 0]
    pg = placeable_grid("troop")
    events = []
    for vid in "AB":
        for m in sorted({x["match"] for x in trs if x["video"] == vid}):
            ms = sorted([x for x in trs if x["video"] == vid and x["match"] == m], key=lambda x: x["t"][0])
            used = set()
            for i, x in enumerate(ms):
                if i in used or x["t"][0] - x["match_t0"] < 2:
                    continue
                c0, r0 = x["col"][0], x["row"][0]
                ri = int(np.clip(r0, 0, 31)) if x["team"] == "blue" else int(np.clip(31 - r0, 0, 31))
                ci = int(np.clip(c0, 0, 17))
                if not pg[ri, ci]:   # born outside the starting deploy area (spawn, pocket, or offset error)
                    continue
                # death spawn / split: a same-team track ended within 1 s and 2 tiles
                if any(y["team"] == x["team"] and 0 <= x["t"][0] - y["t"][-1] < 1.0 and
                       np.hypot(y["col"][-1] - c0, y["row"][-1] - r0) < 2.0 for y in ms if y is not x):
                    continue
                grp = [i]
                for j in range(i + 1, len(ms)):
                    y = ms[j]
                    if y["t"][0] - x["t"][0] > 0.6:
                        break
                    if y["team"] == x["team"] and np.hypot(y["col"][0] - c0, y["row"][0] - r0) < 2.5:
                        grp.append(j)
                used.update(grp)
                g = [ms[k] for k in grp]
                cls = Counter(y["cls"] for y in g if y["cls"]).most_common(1)
                events.append(dict(video=vid, match=m, t=round(x["t"][0] - x["match_t0"], 1), team=x["team"],
                                   col=round(float(np.mean([y["col"][0] for y in g])), 2),
                                   row=round(float(np.mean([y["row"][0] for y in g])), 2),
                                   n=len(g), cls=cls[0][0] if cls else None, ids=[y["id"] for y in g]))
    (TR / "plays.json").write_text(json.dumps(events, indent=0))
    bg = cv2.cvtColor(cv2.imread(str(ROOT / "arena_bg.png")), cv2.COLOR_BGR2RGB)
    from arena_map import tile_to_px
    fig, axs = plt.subplots(1, 2, figsize=(12, 9))
    for ax, team in zip(axs, ("red", "blue")):
        ax.imshow(bg[250:2090]); ax.axis("off")
        e = [e for e in events if e["team"] == team]
        px, py = tile_to_px(np.array([e["col"] for e in e]), np.array([e["row"] for e in e]))
        ax.scatter(px, py - 250, s=25, c="red" if team == "red" else "deepskyblue", edgecolors="k", lw=0.5)
        ax.set_title(f"{'enemy (bot)' if team == 'red' else 'our'} placements, n={len(e)}")
    fig.tight_layout(); fig.savefig(TR / "plays.png", dpi=90)
    print(TR / "plays.png", len(events), "events", Counter(e["team"] for e in events))


def main():
    p = argparse.ArgumentParser()
    p.add_argument("cmd", choices=["classify", "speeds", "plays"])
    p.add_argument("--min-len", type=float, default=2.0)
    p.add_argument("--procs", type=int, default=8)
    a = p.parse_args()
    {"classify": cmd_classify, "speeds": cmd_speeds, "plays": cmd_plays}[a.cmd](a)


if __name__ == "__main__":
    main()
