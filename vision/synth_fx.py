"""Battle effects and obstructions for generate_synth.py (--fx).

Two layers around the units, matching what real frames show (real_val crops, yolo_results/gap/):
  ground (under units):  elixir puddles (purple splats where Elixir Golem pieces died), fireball scorch,
                         earthquake dirt clods, smouldering embers
  overlay (over units):  "0.5" elixir popup (red drop + number, as in footage when golem pieces die),
                         fireball (incoming ball / impact ring + flames / smoke), Zap and troop death cloud
                         (cut from footage, effects/footage/), arrow volleys, firecracker rockets,
                         E-Wiz lightning, Inferno beam, ice-golem / ice-spirit frost bursts
Every overlay piece is returned as an alpha layer so the caller can compute how much of each unit
is still visible (labels of units hidden below MIN_VIS are dropped, see generate_synth.py).

Sprites: effects/sliced/effects_0_NNN.png (slice_effects.py; NNN = index on effects/review sheets).
"""
import math
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).resolve().parents[1]
FX_DIR = ROOT / "effects"
FONT = "/System/Library/Fonts/Supplemental/Arial Black.ttf"

# effects atlas indices (effects/review/candidates_*.jpg)
IDX = {
    "smoke": [16, 21, 28, 656, 660],
    "scorch_dark": [461, 553, 574, 659],
    "ring_fire": [17, 250],
    "glow_fire": [362, 642, 657],
    "flames": [435, 449, 451, 453, 337, 417, 456, 520],
    "flame_lick": [427, 432, 433, 439, 444, 445, 446],
    "fireball": [563, 572],
    "fireball_trail": [19],
    "embers": [33, 36, 44, 141, 161, 652, 658],
    "elixir_splat": [46, 247, 603, 603, 34],
    "elixir_blob_drop": [663],
    "clods": [600, 634, 639, 640, 650, 654],
    "arrows": [82, 92, 123, 173, 243, 260],
    "rockets": [251, 289, 532, 534, 535, 537, 539, 540, 560, 568],
    "bolts": [102, 105, 126, 132, 135, 137, 143, 144, 151, 167, 168, 176, 469, 474],
    "ice": [261, 262, 264, 302, 356, 390, 596],
    "frost": [565, 587, 139, 170],
    "dust": [405, 528, 541, 550, 557, 575, 580, 582, 594],
    "white_glow": [32, 545],
}


def _rgba(path):
    im = cv2.imread(str(path), cv2.IMREAD_UNCHANGED)
    if im is None or im.ndim != 3 or im.shape[2] != 4:
        return None
    return im


class FX:
    def __init__(self, fx_dir=FX_DIR):
        sl = Path(fx_dir) / "sliced"
        self.atlas = {}
        for name, ids in IDX.items():
            crops = [c for c in (_rgba(sl / f"effects_0_{i:03d}.png") for i in ids) if c is not None]
            if crops:
                self.atlas[name] = crops
        self.seq = {}  # footage-cut animations (already at 1180-wide battle scale)
        for name in ("zap_impact", "death_cloud"):
            fr = [c for c in (_rgba(p) for p in sorted((Path(fx_dir) / "footage" / name).glob("f*.png"))) if c is not None]
            if fr:
                self.seq[name] = fr
        self.font = FONT if Path(FONT).exists() else None

    # ---------- helpers ----------
    @staticmethod
    def _xform(crop, scale, angle=0.0, flip=False, alpha_mul=1.0):
        if flip:
            crop = crop[:, ::-1]
        crop = cv2.resize(crop, None, fx=scale, fy=scale,
                          interpolation=cv2.INTER_AREA if scale < 1 else cv2.INTER_LINEAR)
        if angle:
            h, w = crop.shape[:2]
            d = int(math.hypot(h, w)) + 2
            pad = np.zeros((d, d, 4), crop.dtype)
            y0, x0 = (d - h) // 2, (d - w) // 2
            pad[y0:y0 + h, x0:x0 + w] = crop
            M = cv2.getRotationMatrix2D((d / 2, d / 2), angle, 1.0)
            crop = cv2.warpAffine(pad, M, (d, d), flags=cv2.INTER_LINEAR, borderValue=0)
        bgr = crop[..., :3].astype(np.float32)
        a = crop[..., 3].astype(np.float32) / 255 * alpha_mul
        return bgr, a

    def _put(self, img, layers, bgr, a, cx, cy, track=True):
        """Paste centred at (cx, cy); record the alpha layer for visibility bookkeeping."""
        h, w = a.shape
        x, y = int(cx - w / 2), int(cy - h / 2)
        _paste(img, bgr, a, x, y)
        if track and layers is not None:
            layers.append((a, x, y))

    def _sprite(self, img, layers, kind, cx, cy, scale, rng, angle=None, alpha_mul=1.0, track=True, tint=None):
        crop = rng.choice(self.atlas[kind])
        bgr, a = self._xform(crop, scale, rng.uniform(0, 360) if angle is None else angle, rng.random() < 0.5, alpha_mul)
        if tint is not None:
            bgr = bgr * np.array(tint, np.float32)
        self._put(img, layers, np.clip(bgr, 0, 255), a, cx, cy, track)

    # ---------- ground layer (drawn before units) ----------
    def ground(self, img, rng, k, spots, n=None):
        """spots(): random (x, y) inside the arena. Ground marks don't hide units, so not tracked."""
        n = rng.randint(2, 6) if n is None else n
        for _ in range(n):
            cx, cy = spots()
            kind = rng.choices(["elixir", "scorch", "clods", "embers"], [0.35, 0.25, 0.25, 0.15])[0]
            if kind == "elixir" and "elixir_splat" in self.atlas:  # puddles left by golem pieces
                for _ in range(rng.randint(1, 4)):
                    self._sprite(img, None, "elixir_splat", cx + rng.gauss(0, 40 * k), cy + rng.gauss(0, 30 * k),
                                 rng.uniform(0.35, 0.7) * k, rng, alpha_mul=rng.uniform(0.6, 0.95), track=False)
                for _ in range(rng.randint(0, 6)):
                    self._sprite(img, None, "elixir_blob_drop", cx + rng.gauss(0, 60 * k), cy + rng.gauss(0, 45 * k),
                                 rng.uniform(0.4, 0.8) * k, rng, track=False)
            elif kind == "scorch" and "scorch_dark" in self.atlas:  # fireball aftermath on the grass
                s = rng.uniform(2.5, 4.2) * k
                crop = rng.choice(self.atlas["scorch_dark"])
                bgr, a = self._xform(crop, s, 0, False, rng.uniform(0.25, 0.45))
                a = cv2.resize(a, (a.shape[1], int(a.shape[0] * 0.8)))  # arena is foreshortened in y
                bgr = cv2.resize(bgr, (a.shape[1], a.shape[0]))
                self._put(img, None, bgr, a, cx, cy, False)
            elif kind == "clods" and "clods" in self.atlas:  # earthquake: brown clods over ~3 tiles
                for _ in range(rng.randint(8, 20)):
                    self._sprite(img, None, "clods", cx + rng.uniform(-150, 150) * k, cy + rng.uniform(-110, 110) * k,
                                 rng.uniform(0.5, 0.9) * k, rng, tint=(0.55, 0.6, 0.7), track=False)
            elif "embers" in self.atlas:
                for _ in range(rng.randint(2, 6)):
                    self._sprite(img, None, "embers", cx + rng.gauss(0, 50 * k), cy + rng.gauss(0, 40 * k),
                                 rng.uniform(0.6, 1.2) * k, rng, alpha_mul=0.8, track=False)

    # ---------- overlay layer (drawn after units) ----------
    def elixir_popup(self, img, layers, cx, cy, k, rng, text=None, team="red"):
        """Red elixir drop with the amount on top ("0.5"), as in footage when golem pieces die."""
        text = text or rng.choices(["0.5", "1"], [0.85, 0.15])[0]  # footage only shows "0.5"
        S = 4  # supersample
        H = int(rng.uniform(70, 92) * k * S)
        fsz = int(H * 0.62)
        font = ImageFont.truetype(self.font, fsz) if self.font else ImageFont.load_default()
        W = int(H * (1.35 if len(text) > 1 else 1.0))
        im = Image.new("RGBA", (W + 4 * S, H + 4 * S), (0, 0, 0, 0))
        d = ImageDraw.Draw(im)
        drop = (40, 28, 200) if team == "red" else (200, 110, 30)  # RGB
        drop_dark = (120, 10, 40) if team == "red" else (40, 40, 140)
        # elixir drop behind the number, leaning left, offset like the real icon
        r = H * 0.42
        dcx, dcy = W * 0.5, H * 0.6
        d.ellipse([dcx - r, dcy - r, dcx + r, dcy + r], fill=(200, 30, 45, 255) if team == "red" else (40, 110, 220, 255))
        d.polygon([(dcx - r * 0.85, dcy - r * 0.5), (dcx + r * 0.2, dcy - r * 1.75), (dcx + r * 0.85, dcy - r * 0.45)],
                  fill=(200, 30, 45, 255) if team == "red" else (40, 110, 220, 255))
        d.ellipse([dcx - r * 0.55, dcy - r * 0.1, dcx + r * 0.2, dcy + r * 0.7], fill=(150, 15, 35, 255) if team == "red" else (30, 70, 170, 255))
        stroke = max(2, int(fsz * 0.09))
        tw = d.textlength(text, font=font)
        d.text(((W + 4 * S - tw) / 2, H * 0.12), text, font=font, fill=(255, 240, 240, 255),
               stroke_width=stroke, stroke_fill=drop_dark + (255,))
        _ = drop
        arr = np.array(im)
        arr = cv2.resize(arr, (arr.shape[1] // S, arr.shape[0] // S), interpolation=cv2.INTER_AREA)
        bgra = arr[..., [2, 1, 0, 3]]
        bgr, a = self._xform(bgra, 1.0, rng.uniform(-14, 8))
        self._put(img, layers, bgr, a, cx, cy)

    def fireball(self, img, layers, cx, cy, k, rng):
        phase = rng.choices(["incoming", "impact", "smoke"], [0.25, 0.45, 0.3])[0]
        if phase == "incoming" and "fireball" in self.atlas:
            if "fireball_trail" in self.atlas and rng.random() < 0.5:
                self._sprite(img, layers, "fireball_trail", cx - 40 * k, cy - 60 * k, rng.uniform(1.2, 1.6) * k, rng, angle=0)
            self._sprite(img, layers, "fireball", cx, cy, rng.uniform(1.4, 2.0) * k, rng, angle=0)
            return
        if phase == "impact":
            if "fireball" in self.atlas and rng.random() < 0.5:  # ball just landing
                self._sprite(img, layers, "fireball", cx, cy, rng.uniform(1.6, 2.4) * k, rng, angle=0)
            if "ring_fire" in self.atlas:
                self._sprite(img, layers, "ring_fire", cx, cy, rng.uniform(1.3, 1.7) * k, rng, angle=0)
            if "glow_fire" in self.atlas:
                self._sprite(img, layers, "glow_fire", cx, cy, rng.uniform(1.8, 2.8) * k, rng, angle=0, alpha_mul=0.9)
            for _ in range(rng.randint(2, 5)):
                self._sprite(img, layers, "flames", cx + rng.gauss(0, 60 * k), cy + rng.gauss(0, 45 * k),
                             rng.uniform(0.9, 1.5) * k, rng, angle=rng.uniform(-15, 15))
            for _ in range(rng.randint(2, 6)):
                self._sprite(img, layers, "flame_lick", cx + rng.gauss(0, 80 * k), cy + rng.gauss(0, 60 * k),
                             rng.uniform(1.0, 1.6) * k, rng, angle=rng.uniform(-30, 30))
        for _ in range(rng.randint(2, 5)):  # smoke (impact tail or the lingering cloud)
            self._sprite(img, layers, "smoke", cx + rng.gauss(0, 70 * k), cy + rng.gauss(0, 50 * k),
                         rng.uniform(0.8, 1.6) * k, rng, alpha_mul=rng.uniform(0.4, 0.8))

    def footage_seq(self, img, layers, name, cx, cy, k, rng):
        fr = self.seq.get(name)
        if not fr:
            return
        crop = rng.choice(fr[: max(1, int(len(fr) * 0.8))])
        bgr, a = self._xform(crop, k * rng.uniform(0.85, 1.15), 0, rng.random() < 0.5)
        self._put(img, layers, bgr, a, cx, cy)

    def arrows(self, img, layers, cx, cy, k, rng):
        for _ in range(rng.randint(10, 28)):
            self._sprite(img, layers, "arrows", cx + rng.uniform(-220, 220) * k, cy + rng.uniform(-180, 180) * k,
                         rng.uniform(0.9, 1.2) * k, rng, angle=rng.uniform(-12, 12))

    def rockets(self, img, layers, cx, cy, k, rng):
        for _ in range(rng.randint(1, 3)):
            self._sprite(img, layers, "rockets", cx + rng.gauss(0, 60 * k), cy + rng.gauss(0, 60 * k),
                         rng.uniform(0.6, 0.85) * k, rng, angle=rng.uniform(0, 360))
        for _ in range(rng.randint(1, 3)):
            self._sprite(img, layers, "glow_fire", cx + rng.gauss(0, 50 * k), cy + rng.gauss(0, 50 * k),
                         rng.uniform(0.8, 1.3) * k, rng, angle=0, alpha_mul=0.8)

    def bolt(self, img, layers, cx, cy, k, rng):
        self._sprite(img, layers, "bolts", cx, cy - 100 * k, rng.uniform(0.8, 1.1) * k, rng, angle=rng.uniform(-20, 20))

    def frost(self, img, layers, cx, cy, k, rng):
        if "white_glow" in self.atlas and rng.random() < 0.6:
            self._sprite(img, layers, "white_glow", cx, cy, rng.uniform(1.0, 1.6) * k, rng, angle=0, alpha_mul=0.6)
        for _ in range(rng.randint(2, 5)):
            kind = rng.choice(["frost", "ice"])
            self._sprite(img, layers, kind, cx + rng.gauss(0, 50 * k), cy + rng.gauss(0, 40 * k),
                         rng.uniform(0.7, 1.2) * k, rng, alpha_mul=rng.uniform(0.7, 1.0))

    def dust(self, img, layers, cx, cy, k, rng):  # Dark Prince charge / Golem landing dust
        for _ in range(rng.randint(2, 5)):
            self._sprite(img, layers, "dust", cx + rng.gauss(0, 50 * k), cy + rng.gauss(0, 35 * k),
                         rng.uniform(0.9, 1.5) * k, rng, alpha_mul=rng.uniform(0.6, 0.9))

    def inferno_beam(self, img, layers, p0, p1, k, rng):
        """Thick red-orange glowing line from the tower top to its target."""
        H, W = img.shape[:2]
        x0, y0 = int(min(p0[0], p1[0]) - 30), int(min(p0[1], p1[1]) - 30)
        x1, y1 = int(max(p0[0], p1[0]) + 30), int(max(p0[1], p1[1]) + 30)
        w, h = x1 - x0, y1 - y0
        if w <= 0 or h <= 0:
            return
        a = np.zeros((h, w), np.float32)
        q0, q1 = (int(p0[0] - x0), int(p0[1] - y0)), (int(p1[0] - x0), int(p1[1] - y0))
        th = rng.uniform(10, 18) * k
        cv2.line(a, q0, q1, 1.0, max(2, int(th)))
        glow = cv2.GaussianBlur(a, (0, 0), th * 0.8)
        core = np.zeros_like(a)
        cv2.line(core, q0, q1, 1.0, max(1, int(th * 0.35)))
        core = cv2.GaussianBlur(core, (0, 0), 1.5)
        alpha = np.clip(np.maximum(glow * 1.3, core), 0, 1)
        bgr = np.zeros((h, w, 3), np.float32)
        bgr[:] = (30, 90, 255)
        bgr += core[..., None] * np.array([150, 160, 0], np.float32)
        _paste(img, np.clip(bgr, 0, 255), alpha, x0, y0)
        layers.append((alpha, x0, y0))

    def overlay(self, img, layers, units, k, rng, spots, n=None):
        """Effects on top of units. units: list of (name, cx, cy, w, h, team) placed this frame.
        Most effects are centred on or next to a unit, so they cover part of it."""
        n = rng.randint(6, 12) if n is None else n
        # the drawn red "0.5"/"1" elixir popup is off (user, 2026-12-02): it didn't match the footage; the model
        # is to learn the real popups as background noise. elixir_popup() is kept but unused.
        menu = ["fireball", "zap", "death", "arrows", "rockets", "bolt", "frost", "dust"]
        wts = [0.24, 0.12, 0.14, 0.09, 0.09, 0.08, 0.08, 0.06]
        for _ in range(n):
            if units and rng.random() < 0.85:
                name, ux, uy, uw, uh, _t = rng.choice(units)
                cx = ux + rng.uniform(-0.5, 0.5) * uw
                cy = uy + rng.uniform(-0.5, 0.4) * uh
            else:
                cx, cy = spots()
            e = rng.choices(menu, wts)[0]
            if e == "popup":
                self.elixir_popup(img, layers, cx, cy - 30 * k, k, rng)
            elif e == "fireball":
                self.fireball(img, layers, cx, cy, k, rng)
            elif e == "zap":
                self.footage_seq(img, layers, "zap_impact", cx, cy, k, rng)
            elif e == "death":
                self.footage_seq(img, layers, "death_cloud", cx, cy, k, rng)
            elif e == "arrows":
                self.arrows(img, layers, cx, cy, k, rng)
            elif e == "rockets":
                self.rockets(img, layers, cx, cy, k, rng)
            elif e == "bolt":
                self.bolt(img, layers, cx, cy, k, rng)
            elif e == "frost":
                self.frost(img, layers, cx, cy, k, rng)
            else:
                self.dust(img, layers, cx, cy, k, rng)
        # Inferno beam from each inferno tower to the nearest enemy-team unit
        for name, ux, uy, uw, uh, team in units:
            if name == "building_inferno_tower" and rng.random() < 0.7:
                foes = [u for u in units if u[5] != team]
                if foes:
                    f = min(foes, key=lambda u: (u[1] - ux) ** 2 + (u[2] - uy) ** 2)
                    self.inferno_beam(img, layers, (ux, uy - uh * 0.3), (f[1], f[2]), k, rng)


def _paste(dst, src_bgr, src_a, x, y):
    h, w = src_a.shape
    x0, y0, x1, y1 = max(x, 0), max(y, 0), min(x + w, dst.shape[1]), min(y + h, dst.shape[0])
    if x1 <= x0 or y1 <= y0:
        return
    s = (slice(y0 - y, y1 - y), slice(x0 - x, x1 - x))
    a = np.clip(src_a[s], 0, 1)[..., None]
    region = dst[y0:y1, x0:x1].astype(np.float32)
    dst[y0:y1, x0:x1] = (src_bgr[s] * a + region * (1 - a)).astype(np.uint8)
