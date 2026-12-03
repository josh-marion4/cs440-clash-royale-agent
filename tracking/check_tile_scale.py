"""Check the pixel->tile scale with princess-tower range, independent of the badge offset.

    python -I tracking/check_tile_scale.py [--procs 6]   -> table + tracks/scale_check.jpg + tracks/scale_check.json

For an enemy Giant walking at one of our princess towers:
  E1 = its HP bar first appears (the tower's first arrow landed; tower range 7.5 edge-to-edge),
  E2 = it stops at the tower (its own range 1.2).
Between E1 and E2 it walks (7.5 - 1.2) - v * flight tiles, where flight = arrow time at 10 tiles/s.
The badge->body offset cancels (same offset at both events). Two readouts:
  path length E1->E2 through arena_map (tests the pixel->tile scale),
  time E1->E2 (no pixels; tests speed + range from the TOMLs).
Predictions (Giant 0.75 tiles/s, centre distance at first shot 7.5+1.0+0.75 = 9.25 -> flight 0.93 s):
  TOML speeds right + my scale right   : path 5.60 tiles, dt 7.47 s
  TOML speeds right + my scale 1.18 off: path 6.61 "tiles", dt 7.47 s
  units really 1.18x faster, scale right: path 5.48 tiles, dt 6.19 s
"""
import argparse
import json
import sys
from multiprocessing import Pool
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "vision"), str(ROOT / "tracking"), str(ROOT / "rl")]  # run from anywhere
from arena_map import px_to_tile  # noqa: E402
from track_badges import frames, videos  # noqa: E402

TOWERS = {"left": (3.5, 25.5), "right": (14.5, 25.5)}
BODY_DY = 92          # badge centre -> Giant body centre (px), only for proximity tests
V, R_TOWER, R_GIANT, RANGE_T, RANGE_G, PROJ = 0.75, 1.0, 0.75, 7.5, 1.2, 10.0


def body_tiles(x, y):
    c, r = px_to_tile(np.asarray(x), np.asarray(y) + BODY_DY)
    return np.asarray(c), np.asarray(r)


def load():
    cls = json.loads((ROOT / "tracks" / "classes.json").read_text())
    out = {}
    for vid in "AB":
        d = json.loads((ROOT / "tracks" / f"{vid}.json").read_text())
        T = json.loads((ROOT / "tracks" / f"towers_{vid}.json").read_text())
        out[vid] = (d, T)
        for x in d["tracks"]:
            x["cls"] = cls.get(x["id"], {}).get("cls")
    return out


def chain_back(x, trs, max_gap=1.5, max_px=90):
    """Prepend earlier fragments of the same unit (badge lost for a moment -> new track id)."""
    t, xs, ys = list(x["t"]), list(x["x"]), list(x["y"])
    ids = [x["id"]]
    while True:
        prev = [y for y in trs if y["team"] == x["team"] and y["id"] not in ids
                and t[0] - max_gap <= y["t"][-1] < t[0]
                and np.hypot(y["x"][-1] - xs[0], y["y"][-1] - ys[0]) < max_px]
        if not prev:
            break
        y = min(prev, key=lambda y: np.hypot(y["x"][-1] - xs[0], y["y"][-1] - ys[0]))
        t, xs, ys = y["t"] + t, y["x"] + xs, y["y"] + ys
        ids.append(y["id"])
    return t, xs, ys, ids


def find_walks(data):
    walks = []
    for vid, (d, T) in data.items():
        trs = d["tracks"]
        for x in trs:
            if x["cls"] not in ("giant", "balloon") or x["team"] != "red" or x["match"] < 1:
                continue
            tt, xx, yy, ids = chain_back(x, trs)
            t = np.array(tt); c, r = body_tiles(xx, yy)
            if r.max() < 20:
                continue
            for side, (tc, tr) in TOWERS.items():
                dist = np.hypot(c - tc, r - tr)
                near = np.nonzero(dist < 4.5)[0]
                if not len(near):
                    continue
                # E2: first time it is (nearly) stationary for >= 1 s near the tower
                e2 = None
                for i in near:
                    j = np.searchsorted(t, t[i] + 1.0)
                    if j >= len(t):
                        break
                    if np.hypot(c[j] - c[i], r[j] - r[i]) < 0.3:
                        e2 = i
                        break
                if e2 is None:
                    continue
                # tower must stand at E2
                rec = min(T, key=lambda q: abs(q["t"] - t[e2]))
                if (rec.get(f"our_{side}") or 0) < 0.05:
                    continue
                # interference: blue tracks within 8 tiles in the 10 s before E2
                t0 = t[e2] - 10
                blue = False
                for y in trs:
                    if y["team"] != "blue" or y["t"][-1] < t0 or y["t"][0] > t[e2]:
                        continue
                    ty = np.array(y["t"]); sel = (ty >= t0) & (ty <= t[e2])
                    if not sel.any():
                        continue
                    yc, yr = np.array(y["col"])[sel], np.array(y["row"])[sel]
                    gi = np.clip(np.searchsorted(t, ty[sel]), 0, len(t) - 1)
                    if (np.hypot(yc - c[gi], yr - r[gi]) < 8).any():
                        blue = True
                        break
                if dist[0] < 9.5:   # walk must start before the tower's first shot
                    continue
                walks.append(dict(video=vid, id=x["id"], cls=x["cls"], pieces=len(ids), side=side,
                                  t_e2=float(t[e2]), blue_nearby=blue, t=tt, x=xx, y=yy))
                break
    return walks


def bar_present(frame, bx, by):
    """Damaged-unit HP bar right of the badge (badge top-left bx, by): a horizontal band of
    red fill / dark-red empty / white flash pixels."""
    x0, x1, y0, y1 = int(bx + 34), int(bx + 90), int(by + 4), int(by + 22)
    if x0 < 0 or y0 < 0 or x1 > frame.shape[1] or y1 > frame.shape[0]:
        return False
    hsv = cv2.cvtColor(frame[y0:y1, x0:x1], cv2.COLOR_BGR2HSV)
    h, s, v = hsv[..., 0].astype(int), hsv[..., 1].astype(int), hsv[..., 2].astype(int)
    red = ((h > 160) | (h < 8)) & (s > 110) & (v > 60)
    white = (s < 45) & (v > 215)
    band = (red | white).mean(1)          # per row: fraction of the strip width that is bar-coloured
    return int((band > 0.8).sum()) >= 5   # at least 5 rows of full-width bar


def measure(w):
    cv2.setNumThreads(1)
    f = videos()[w["video"]]
    t = np.array(w["t"]); xs = np.array(w["x"]); ys = np.array(w["y"])
    a, b = w["t_e2"] - 14, w["t_e2"] + 0.2
    seq = []
    keep = {}
    for tf, fr in frames(f, max(t[0], a), b, 10):
        i = int(np.argmin(np.abs(t - tf)))
        if abs(t[i] - tf) > 0.15:
            seq.append((tf, None)); continue
        bx, by = xs[i] - 16.5, ys[i] - 18.5
        p = bar_present(fr, bx, by)
        seq.append((tf, p))
        keep[round(tf, 1)] = fr[int(max(0, by - 60)):int(by + 300), int(max(0, bx - 140)):int(bx + 200)].copy()
    e1 = None
    for k in range(len(seq) - 1):
        if seq[k][1] and seq[k + 1][1]:
            e1 = seq[k][0]; break
    had_bar_at_start = bool(seq and seq[0][1])
    res = dict(w, e1=e1, had_bar_at_start=had_bar_at_start)
    res.pop("t"); res.pop("x"); res.pop("y")
    if e1 is not None:
        i1, i2 = int(np.argmin(np.abs(t - e1))), int(np.argmin(np.abs(t - w["t_e2"])))
        c, r = px_to_tile(xs[[i1, i2]], ys[[i1, i2]])
        res.update(dt=round(w["t_e2"] - e1, 2), path_tiles=round(float(np.hypot(c[1] - c[0], r[1] - r[0])), 2),
                   path_px=[round(float(xs[i2] - xs[i1]), 1), round(float(ys[i2] - ys[i1]), 1)],
                   crop_e1=keep.get(round(e1, 1)), crop_e2=keep.get(min(keep, key=lambda q: abs(q - w["t_e2"]))))
    return res


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--procs", type=int, default=6)
    a = p.parse_args()
    walks = find_walks(load())
    print(f"{len(walks)} Giant walks ending at a standing princess tower; "
          f"{sum(w['blue_nearby'] for w in walks)} with our units within 8 tiles")
    with Pool(a.procs) as pool:
        res = pool.map(measure, walks)
    for r in res:
        print("  ", r["id"], r["cls"], r["side"], "pieces", r["pieces"], "e1", r.get("e1"), "e2", round(r["t_e2"], 1),
              "dt", r.get("dt"), "path", r.get("path_tiles"), "own-units-near", r["blue_nearby"],
              "bar-at-start", r["had_bar_at_start"])
    good = [r for r in res if r.get("e1") is not None and not r["had_bar_at_start"] and 3.0 <= r["dt"] <= 12.0]
    print(f"{len(good)} usable walks (bar found, undamaged at start, 3 s <= dt <= 12 s); "
          f"{sum(not r['blue_nearby'] for r in good)} without own units within 8 tiles\n")
    print(f"{'walk':12s} {'class':8s} {'side':5s} {'dt s':>6s} {'path tiles':>10s} {'speed':>6s}  path px (dx, dy)")
    for r in good:
        print(f"{r['id']:12s} {r['cls']:8s} {r['side']:5s} {r['dt']:6.2f} {r['path_tiles']:10.2f} "
              f"{r['path_tiles'] / r['dt']:6.2f}  {r['path_px']}")
    for cl, (v, rad, rng) in {"giant": (0.75, 0.75, 1.2), "balloon": (1.0, 0.5, 0.1)}.items():
        d0 = RANGE_T + R_TOWER + rad
        fl = d0 / PROJ
        path = (RANGE_T - rng) - v * fl
        print(f"  {cl}: predicted path {path:.2f} tiles (x1.18 = {path * 1.18:.2f}), dt {path / v:.2f} s "
              f"(units 1.18x faster: {((RANGE_T - rng) - 1.18 * v * fl) / (1.18 * v):.2f} s)")
    for cl in ("giant", "balloon"):
        g = [r for r in good if r["cls"] == cl]
        if not g:
            continue
        dt = np.array([r["dt"] for r in g]); pt = np.array([r["path_tiles"] for r in g])
        print(f"{cl}: n={len(g)} median dt {np.median(dt):.2f} s, median path {np.median(pt):.2f} tiles, "
              f"median speed by my mapping {np.median(pt / dt):.2f} tiles/s")
    if False:
        dt = np.array([r["dt"] for r in good]); pt = np.array([r["path_tiles"] for r in good])
        print(f"\nmedian dt {np.median(dt):.2f} s (IQR {np.percentile(dt, 25):.2f}-{np.percentile(dt, 75):.2f}), "
              f"median path {np.median(pt):.2f} tiles (IQR {np.percentile(pt, 25):.2f}-{np.percentile(pt, 75):.2f})")
        print("predicted: scale+speed right  path 5.60, dt 7.47 | scale 1.18 off  path 6.61, dt 7.47 | "
              "units 1.18x faster  path 5.48, dt 6.19")
        print(f"implied: speed = path/dt = {np.median(pt / dt):.2f} tiles/s by my mapping (TOML Giant 0.75)")
    tiles = []
    for r in good[:8]:
        for key, lab in (("crop_e1", "E1 first bar"), ("crop_e2", "E2 stopped")):
            im = r.get(key)
            if im is None or im.size == 0:
                continue
            im = cv2.resize(im, (340, 360))
            cv2.putText(im, f"{r['id']} {lab}", (6, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 255), 2)
            cv2.rectangle(im, (int((140 + 34) * 340 / 340), int((60 + 4) * 360 / 360)),
                          (int((140 + 90) * 340 / 340), int((60 + 22) * 360 / 360)), (0, 255, 255), 1)
            tiles.append(im)
    if tiles:
        rows = [np.hstack(tiles[i:i + 4] + [np.zeros_like(tiles[0])] * (4 - len(tiles[i:i + 4])))
                for i in range(0, len(tiles), 4)]
        cv2.imwrite(str(ROOT / "tracks" / "scale_check.jpg"), np.vstack(rows))
        print(ROOT / "tracks" / "scale_check.jpg")
    for r in res:
        r.pop("crop_e1", None); r.pop("crop_e2", None)
    (ROOT / "tracks" / "scale_check.json").write_text(json.dumps(res, indent=0))


if __name__ == "__main__":
    main()
