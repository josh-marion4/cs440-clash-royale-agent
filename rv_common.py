"""Shared helpers for real-footage work: level-badge finder, team recolour, sprite fit.

find_badges(frame)       -> [(team, x, y, score)] top-left of each "15" level badge
to_red(rgba)             -> sprite with team blue swapped for team red
Fitter(...).fit(...)     -> best (class, box) for the unit under a badge

The fit score is how much better the pasted sprite explains the frame than the
empty arena background does (sum over opaque sprite pixels of
|bg - frame|^2 - |sprite - frame|^2). It has no bias towards small templates,
unlike plain SQDIFF, so it can choose between classes and scales.
"""
import json
import random
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).parent
ARENA_Y = (250, 2090)

# Which side plays which unit classes (see CLAUDE.md "The 16 cards").
TEAM_CLASSES = {
    "red": ["giant", "dark_witch", "bats", "electro_wizard", "black_knight", "firecracker_dl",
            "balloon", "building_mega_bomb"],  # mega bomb = Balloon death bomb (enemy)
    "blue": ["building_inferno_tower", "building_xbow", "elixir_golem", "golemite", "elixir_blob",
             "snowman", "witch", "skeleton", "ice_spirits"],
}


def load_badges():
    return {t: cv2.imread(str(ROOT / "hud" / f"badge_{t}.png"), cv2.IMREAD_UNCHANGED) for t in ("red", "blue")}


def find_badges(frame, tpl=None, thresh=0.95, min_sep=20):
    tpl = tpl or load_badges()
    arena = frame[ARENA_Y[0]:ARENA_Y[1]]
    out = []
    for team, b in tpl.items():
        mask = (b[..., 3] > 128).astype(np.uint8)
        r = cv2.matchTemplate(arena, b[..., :3], cv2.TM_CCORR_NORMED, mask=mask)
        r = np.nan_to_num(r, nan=0, posinf=0, neginf=0)
        ys, xs = np.nonzero(r > thresh)
        taken = []
        for i in np.argsort(-r[ys, xs]):
            x, y = int(xs[i]), int(ys[i])
            if all(abs(x - a) > min_sep or abs(y - c) > min_sep for a, c in taken):
                taken.append((x, y))
                out.append((team, x, y + ARENA_Y[0], float(r[y, x])))
    return out


def to_red(im):
    """Swap team blue (hue 95-115) for team red, as enemy units look in footage."""
    hsv = cv2.cvtColor(im[..., :3], cv2.COLOR_BGR2HSV)
    m = (hsv[..., 0] >= 95) & (hsv[..., 0] <= 115) & (hsv[..., 1] > 80)
    hsv[..., 0] = np.where(m, (hsv[..., 0].astype(int) + 72) % 180, hsv[..., 0])
    out = im.copy()
    out[..., :3] = cv2.cvtColor(hsv, cv2.COLOR_HSV2BGR)
    return out


class Fitter:
    def __init__(self, bodies=ROOT / "bodies", sizes=ROOT / "sizes.json", bg=ROOT / "arena_bg.png",
                 n_crops=16, seed=0):
        self.bodies, self.n, self.seed = Path(bodies), n_crops, seed
        self.sizes = json.loads(Path(sizes).read_text())
        self.bg = cv2.imread(str(bg)).astype(np.float32)
        self.cache = {}

    def sprites(self, cls, red):
        key = (cls, red)
        if key not in self.cache:
            recs = json.loads((self.bodies / cls / "index.json").read_text())
            ims = [cv2.imread(str(self.bodies / cls / r["file"]), cv2.IMREAD_UNCHANGED) for r in recs]
            med = float(np.median([im.shape[0] for im in ims]))
            if cls == "balloon":  # native team crops: idx 0 red, 3 blue
                ims = [im for im, r in zip(ims, recs) if r["idx"] == (0 if red else 3)]
            else:
                random.Random(self.seed).shuffle(ims)
                ims = ims[:self.n]
                if red:
                    ims = [to_red(im) for im in ims]
            ims = ims + [im[:, ::-1].copy() for im in ims]
            self.cache[key] = (ims, self.sizes[cls] / med)
        return self.cache[key]

    def fit(self, frame, bx, by, classes, red, ds=2, rel_scales=(0.88, 0.94, 1.0, 1.06, 1.12)):
        """bx,by = badge top-left. Returns best and runner-up class with boxes."""
        H, W = frame.shape[:2]
        x0, x1 = max(0, bx - 260), min(W, bx + 300)
        y0, y1 = max(0, by - 40), min(H, by + 480)
        F = frame[y0:y1, x0:x1].astype(np.float32)
        B = self.bg[y0:y1, x0:x1].copy()
        B *= (np.median(F.reshape(-1, 3), 0) + 1) / (np.median(B.reshape(-1, 3), 0) + 1)  # tint / exposure
        F = cv2.resize(F, None, fx=1 / ds, fy=1 / ds, interpolation=cv2.INTER_AREA)
        B = cv2.resize(B, None, fx=1 / ds, fy=1 / ds, interpolation=cv2.INTER_AREA)
        D = ((B - F) ** 2).sum(2).astype(np.float32)
        per_class = []
        for cls in classes:
            ims, base = self.sprites(cls, red)
            best = (-1e18, None)
            for im in ims:
                for rs in rel_scales:
                    s = base * rs / ds
                    t = cv2.resize(im, None, fx=s, fy=s, interpolation=cv2.INTER_AREA)
                    if t.shape[0] >= F.shape[0] or t.shape[1] >= F.shape[1] or t.shape[0] < 5:
                        continue
                    m = (t[..., 3] > 128).astype(np.float32)
                    if m.sum() < 20:
                        continue
                    sq = cv2.matchTemplate(F, t[..., :3].astype(np.float32), cv2.TM_SQDIFF, mask=np.dstack([m] * 3))
                    gain = cv2.matchTemplate(D, m, cv2.TM_CCORR)
                    r = np.nan_to_num(gain - sq, nan=-1e18, neginf=-1e18, posinf=-1e18)
                    # unit's top edge sits just under the badge, centre roughly under badge+bar
                    ys, xs = np.nonzero(m)
                    top = (np.arange(r.shape[0]) + ys.min()) * ds + y0
                    cx = (np.arange(r.shape[1]) + (xs.min() + xs.max()) / 2) * ds + x0
                    ok = (top[:, None] >= by - 25) & (top[:, None] <= by + 80) & \
                         (cx[None, :] >= bx - 40) & (cx[None, :] <= bx + 120)
                    r = np.where(ok, r, -1e18)
                    v = float(r.max())
                    if v > best[0]:
                        ry, rx = np.unravel_index(r.argmax(), r.shape)
                        box = [int((rx + xs.min()) * ds + x0), int((ry + ys.min()) * ds + y0),
                               int((xs.max() - xs.min() + 1) * ds), int((ys.max() - ys.min() + 1) * ds)]
                        best = (v, box)
            if best[1] is not None:
                per_class.append((best[0], cls, best[1]))
        per_class.sort(key=lambda t: -t[0])
        return per_class


def find_badges_fast(frame, tpl=None, thresh=0.95, coarse=0.88, min_sep=20, s=0.5):
    """Same result as find_badges, ~10x faster: masked match at half scale finds candidates,
    then each is re-scored at full resolution in a small window (same threshold)."""
    tpl = tpl or load_badges()
    arena = frame[ARENA_Y[0]:ARENA_Y[1]]
    small = cv2.resize(arena, None, fx=s, fy=s, interpolation=cv2.INTER_AREA)
    out = []
    for team, b in tpl.items():
        mask = (b[..., 3] > 128).astype(np.uint8)
        bs = cv2.resize(b, None, fx=s, fy=s, interpolation=cv2.INTER_AREA)
        ms = (bs[..., 3] > 128).astype(np.uint8)
        r = np.nan_to_num(cv2.matchTemplate(small, bs[..., :3], cv2.TM_CCORR_NORMED, mask=ms), nan=0, posinf=0, neginf=0)
        ys, xs = np.nonzero(r > coarse)
        cands = []
        for i in np.argsort(-r[ys, xs]):
            x, y = int(xs[i] / s), int(ys[i] / s)
            if all(abs(x - a) > 6 or abs(y - c) > 6 for a, c in cands):
                cands.append((x, y))
        h, w = b.shape[:2]
        found = []
        for x, y in cands:
            x0, y0 = max(0, x - 6), max(0, y - 6)
            win = arena[y0:y + h + 6, x0:x + w + 6]
            if win.shape[0] < h or win.shape[1] < w:
                continue
            rr = np.nan_to_num(cv2.matchTemplate(win, b[..., :3], cv2.TM_CCORR_NORMED, mask=mask), nan=0, posinf=0, neginf=0)
            yy, xx = np.unravel_index(rr.argmax(), rr.shape)
            if rr[yy, xx] > thresh:
                found.append((float(rr[yy, xx]), x0 + int(xx), y0 + int(yy)))
        taken = []
        for sc, x, y in sorted(found, reverse=True):
            if all(abs(x - a) > min_sep or abs(y - c) > min_sep for a, c in taken):
                taken.append((x, y))
                out.append((team, x, y + ARENA_Y[0], sc))
    return out
