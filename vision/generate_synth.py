"""Generate a synthetic YOLO detection dataset from sliced troop sprites.

Pastes random body crops onto the real arena background, adds what real
gameplay frames show around units (shadows, level badges, damaged HP bars in
team colour, the red "can't deploy here" tint), and writes YOLO labels.

Inputs (defaults assume you run from the project folder):
    bodies/               clean body crops from build_bodies.py (run after review_sheets.py)
    arena_bg.png          clean background from your recording
    sizes.json (optional) {"troop": on-screen height in px at 1180-wide frames of
                          the class's median-height crop}. One scale per class
                          (target / median crop height), so poses keep their
                          relative sizes. Classes not listed use --global-scale.
    flying.json (optional) ["bats", "balloon", ...] for a larger shadow offset

Usage:
    python vision/generate_synth.py --n 4000 --out synth_ds
    python vision/generate_synth.py --n 12 --out preview --preview   # draws boxes so you can check

Then train:
    yolo detect train data=synth_ds/data.yaml model=yolov8s.pt imgsz=1280 epochs=60 batch=16

Classes are troop names. Team is not a class: read it after detection from the
colour of the level badge / HP bar above each box (red = enemy, blue = yours).
"""
import argparse
import json
import random
from pathlib import Path

import cv2
import numpy as np

# Layout of the 1180x2556 recording (scaled automatically for other sizes).
REF_W = 1180
ARENA_Y = (250, 2080)     # below the top HUD, above the card hand
ARENA_X = (40, 1140)
ENEMY_TINT_Y = (350, 1190)  # area tinted red while you hold a card
RIVER_Y = 1190

# HP bar colours (BGR), sampled from your footage and screenshot.
BAR_FILL = {"blue": (250, 207, 137), "red": (98, 59, 208)}
BAR_FILL_LOW = {"blue": (250, 240, 200), "red": (175, 128, 237)}  # paler when nearly dead
BAR_OUTLINE = {"blue": (60, 40, 8), "red": (31, 17, 103)}
BAR_EMPTY = {"blue": (110, 79, 68), "red": (72, 51, 88)}
LOW_HP = 0.25
HUD_DIR = Path(__file__).resolve().parents[1] / "hud"

import sys  # noqa: E402
ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "vision"), str(ROOT / "tracking"), str(ROOT / "rl")]  # run from anywhere
from rv_common import TEAM_CLASSES, to_red  # noqa: E402  (deck per team, blue->red recolour)
from arena_map import px_to_tile, walkable_grid  # noqa: E402

WALKABLE = walkable_grid()  # (32 rows, 18 cols): ground units never stand on towers or water

CLASS_TEAM = {c: t for t, cs in TEAM_CLASSES.items() for c in cs}  # classes not listed: random team
# spawns drawn next to their parent: (class, min, max)
COMPANIONS = {"dark_witch": [("bats", 1, 3)], "witch": [("skeleton", 1, 4)],
              "ice_spirits": [("ice_spirits", 0, 1)], "bats": [("bats", 1, 3)],
              "golemite": [("golemite", 0, 1)], "elixir_blob": [("elixir_blob", 0, 3)]}
# v2 (after the first real-val result, 0.54 mAP50): weak small/swarm classes are sampled more often,
# and swarms come in tighter, bigger groups, as in footage (yolo_results/gap/*.jpg)
CLASS_WEIGHT = {"bats": 2.0, "ice_spirits": 2.0, "elixir_blob": 2.0, "golemite": 1.5, "electro_wizard": 1.5,
                "building_mega_bomb": 1.5}
SWARM = {"bats": (2, 5, 75), "elixir_blob": (1, 3, 70), "skeleton": (1, 4, 70)}  # extra copies, spread px
UI_CLASSES = {"elixir_drop"}  # game UI drawn over the arena: real cutouts only, no shadow, drawn last
DROP_P = 0.5  # share of frames with a deploy-cost drop
MIN_SEP = 38  # px at 1180 wide: units of one class are never stacked closer (near-identical boxes are
              # merged by NMS at inference, so they can't be learned and teach "one box per pile")
# chance a unit shows an HP bar: bats / ice spirits die in one hit, so real ones almost never show one
BAR_P = {"bats": 0.05, "ice_spirits": 0.1}


def load_sprites(sliced, body_groups):
    sprites = {}
    for tdir in sorted(p for p in Path(sliced).iterdir() if p.is_dir() and p.name != "review"):
        idx = tdir / "index.json"
        if not idx.exists():
            continue
        groups = set(body_groups.get(tdir.name, [0]))
        crops = []
        for r in json.loads(idx.read_text()):
            if r.get("group", 0) in groups and (tdir / r["file"]).exists():
                im = cv2.imread(str(tdir / r["file"]), cv2.IMREAD_UNCHANGED)
                if im is not None and im.shape[2] == 4:
                    crops.append(im)
        if crops:
            sprites[tdir.name] = crops
    return sprites


def load_real_cutouts(folder):
    """real_cutouts/ from cut_real_units.py: units cut from footage with SAM, at battle scale, with their
    own real badge / HP bar when the game showed one. Returns {class: [dict(img, unit, badge)]}."""
    folder = Path(folder)
    rej_f = Path(__file__).resolve().parents[1] / "cutout_rejects.json"
    rej = {c: set(v) for c, v in json.loads(rej_f.read_text()).items() if not c.startswith("_")} if rej_f.exists() else {}
    out = {}
    for r in json.loads((folder / "index.json").read_text()):
        if int(Path(r["file"]).stem[-5:]) in rej.get(r["cls"], ()):
            continue
        im = cv2.imread(str(folder / r["file"]), cv2.IMREAD_UNCHANGED)
        if im is not None and im.shape[2] == 4:
            out.setdefault(r["cls"], []).append(dict(img=im, unit=r["unit"], badge=r["has_badge"], team=r["team"]))
    return out


def alpha_paste(dst, src_bgr, src_a, x, y):
    """Blend src (h,w,3) with alpha (h,w) in [0,1] onto dst at (x,y), clipped."""
    h, w = src_a.shape
    x0, y0, x1, y1 = max(x, 0), max(y, 0), min(x + w, dst.shape[1]), min(y + h, dst.shape[0])
    if x1 <= x0 or y1 <= y0:
        return
    s = (slice(y0 - y, y1 - y), slice(x0 - x, x1 - x))
    a = src_a[s][..., None]
    region = dst[y0:y1, x0:x1].astype(np.float32)
    dst[y0:y1, x0:x1] = (src_bgr[s] * a + region * (1 - a)).astype(np.uint8)


def add_shadow(img, alpha, x, y, flying, k):
    off = (int(-10 * k), int((70 if flying else 22) * k))  # light from the upper right, as tower shadows
    sh = cv2.GaussianBlur(alpha, (0, 0), max(1.0, 4 * k)) * (0.28 if flying else 0.4)
    alpha_paste(img, np.zeros(alpha.shape + (3,), np.float32), sh, x + off[0], y + off[1])


def rounded_bar(w, h, r):
    m = np.zeros((h, w), np.uint8)
    r = max(1, min(r, h // 2, w // 2))
    cv2.rectangle(m, (r, 0), (w - 1 - r, h - 1), 255, -1)
    cv2.rectangle(m, (0, r), (w - 1, h - 1 - r), 255, -1)
    for cx, cy in [(r, r), (w - 1 - r, r), (r, h - 1 - r), (w - 1 - r, h - 1 - r)]:
        cv2.circle(m, (cx, cy), r, 255, -1)
    return m.astype(np.float32) / 255


def draw_hp_bar(img, x0, yc, bw, bh, frac, team, k):
    """Dark rounded outline, team-colour fill from the left, dark empty part."""
    col = (BAR_FILL_LOW if frac < LOW_HP else BAR_FILL)[team]
    outline = rounded_bar(bw, bh, bh // 2)
    alpha_paste(img, np.full((bh, bw, 3), BAR_OUTLINE[team], np.float32), outline, x0, yc - bh // 2)
    t = max(1, int(2 * k))
    iw, ih = bw - 2 * t, bh - 2 * t
    if iw > 2 and ih > 1:
        inner = rounded_bar(iw, ih, ih // 2)
        alpha_paste(img, np.full((ih, iw, 3), BAR_EMPTY[team], np.float32), inner, x0 + t, yc - ih // 2)
        fw = max(1, int(iw * frac))
        fill = np.zeros((ih, iw, 3), np.float32) + col
        fill[ih - max(1, ih // 4):] = np.array(col) * 0.72  # darker bottom band, as in game
        a = inner.copy(); a[:, fw:] = 0
        alpha_paste(img, fill, a, x0 + t, yc - ih // 2)


def draw_badge_and_bar(img, x, y, w, team, k, rng, hud, is_building=False, bar_p=0.5):
    """Paste the real level badge (cut from footage) above the unit; damaged
    units and buildings also get an HP bar to the right of the badge."""
    badge = hud[team]
    s = rng.uniform(0.95, 1.05) * k
    b = cv2.resize(badge, None, fx=s, fy=s, interpolation=cv2.INTER_AREA if s < 1 else cv2.INTER_LINEAR)
    bh, bw = b.shape[:2]
    show_bar = is_building or rng.random() < bar_p
    bar_w = int(rng.uniform(55, 105) * k)
    # badge+bar group is centred over the unit; badge alone sits roughly centred
    group_w = bw + (bar_w if show_bar else 0)
    bx = int(x + w / 2 - group_w / 2 + rng.uniform(-6, 6) * k)
    by = int(y - bh + rng.uniform(0, 14) * k)
    if show_bar:
        draw_hp_bar(img, bx + bw - int(2 * k), by + bh // 2, bar_w, max(6, int(17 * k)),
                    rng.uniform(0.05, 1.0) if not is_building else rng.uniform(0.2, 1.0), team, k)
    alpha_paste(img, b[..., :3].astype(np.float32), b[..., 3].astype(np.float32) / 255, bx, by)
    return b[..., 3].astype(np.float32) / 255, bx, by


def visible_fraction(a, x, y, later, W, H):
    """Share of a unit's in-frame body pixels still visible after the later layers are composited."""
    h, w = a.shape
    vis = a.copy()
    vis[a <= 0.3] = 0
    for la, lx, ly in later:
        lh, lw = la.shape
        ox0, oy0, ox1, oy1 = max(x, lx), max(y, ly), min(x + w, lx + lw), min(y + h, ly + lh)
        if ox1 <= ox0 or oy1 <= oy0:
            continue
        vis[oy0 - y:oy1 - y, ox0 - x:ox1 - x] *= 1 - np.clip(la[oy0 - ly:oy1 - ly, ox0 - lx:ox1 - lx], 0, 1)
    fx0, fy0, fx1, fy1 = max(0, -x), max(0, -y), min(w, W - x), min(h, H - y)
    body = (a[fy0:fy1, fx0:fx1] > 0.3).sum()
    return float((vis[fy0:fy1, fx0:fx1] > 0.5).sum()) / max(1, body)


def make_frame(bg, sprites, classes, cfg, rng, hud, real_bg=None, fx=None):
    H, W = bg.shape[:2]
    k = W / REF_W
    img = bg.copy()
    if real_bg is not None:
        # a real match frame with its units erased (build_backgrounds.py): it already carries the
        # real tint state, effects, HUD and card hand, so no synthetic tint
        img = cv2.resize(real_bg, (W, H)) if real_bg.shape[:2] != (H, W) else real_bg.copy()
    elif rng.random() < 0.45:  # red deploy-forbidden tint over enemy half (~45% of real frames)
        y0, y1 = int(ENEMY_TINT_Y[0] * k), int(ENEMY_TINT_Y[1] * k)
        if hud.get("tint") is not None:  # per-pixel strength from real tinted frames: ground only, not towers, plus border
            t = cv2.resize(hud["tint"], (W, H)).astype(np.float32)[..., None] / 255
            img[:] = (img * (1 - t) + np.array((26, 18, 219), np.float32) * t).astype(np.uint8)
        else:
            tint = np.full_like(img[y0:y1], (26, 18, 219))  # colour + strength fitted to real tinted frames
            img[y0:y1] = cv2.addWeighted(img[y0:y1], 0.64, tint, 0.36, 0)

    # Real fights are clusters of overlapping units, not uniform scatter: pick 1-3
    # fight centres, place most units around one, a few anywhere.
    centres = [(rng.uniform(ARENA_X[0] + 100, ARENA_X[1] - 100) * k, rng.uniform(ARENA_Y[0] + 80, ARENA_Y[1] - 80) * k)
               for _ in range(rng.randint(1, 3))]

    def place():
        if rng.random() < 0.8:
            cx0, cy0 = rng.choice(centres)
            return (min(max(rng.gauss(cx0, 140 * k), ARENA_X[0] * k), ARENA_X[1] * k),
                    min(max(rng.gauss(cy0, 140 * k), ARENA_Y[0] * k), ARENA_Y[1] * k))
        return rng.uniform(ARENA_X[0] * k, ARENA_X[1] * k), rng.uniform(ARENA_Y[0] * k, ARENA_Y[1] * k)

    def make(name, cx, cy):
        if cfg.real is not None:  # real cutout: native scale and colours, its own badge (or none)
            e = rng.choice(cfg.real[name])
            crop, (ux0, uy0, ux1, uy1) = e["img"], e["unit"]
            if not e["badge"] and name not in UI_CLASSES and rng.random() < 0.5:  # mirror only without digits
                crop = crop[:, ::-1]
                ux0, ux1 = crop.shape[1] - ux1, crop.shape[1] - ux0
            s = rng.uniform(0.95, 1.05) * k
            crop = cv2.resize(crop, None, fx=s, fy=s, interpolation=cv2.INTER_AREA if s < 1 else cv2.INTER_LINEAR)
            ub = (int(ux0 * s), int(uy0 * s), int(ux1 * s), int(uy1 * s))
            ucx, ucy = (ub[0] + ub[2]) / 2, (ub[1] + ub[3]) / 2  # place by the unit's centre, not the badge's
            if not e["badge"] and name in cfg.buildings and name != "building_mega_bomb":
                ub = ub + ("needs_badge",)  # footage always shows a badge on these: draw the real one
            return (cy, name, crop, int(cx - ucx), int(cy - ucy), e["team"] or CLASS_TEAM.get(name), ub)
        crop = rng.choice(sprites[name])
        team = CLASS_TEAM.get(name) or rng.choice(["red", "blue"])
        if team == "red" and name != "balloon":  # body frames are drawn in team blue
            crop = to_red(crop)
        if rng.random() < 0.5:
            crop = crop[:, ::-1]  # the game mirrors sprites for the other half of directions
        target_h = cfg.sizes.get(name)
        scale = (target_h * k / cfg.median_h[name]) if target_h else cfg.global_scale * k
        scale *= rng.uniform(0.9, 1.1)
        crop = cv2.resize(crop, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA if scale < 1 else cv2.INTER_LINEAR)
        h, w = crop.shape[:2]
        return (cy, name, crop, int(cx - w / 2), int(cy - h / 2), team, None)

    pos = []  # (name, cx, cy) placed so far

    def ok(name, cx, cy):
        if name not in cfg.flying:  # ground units and buildings: walkable tile only (no towers, no river)
            c, r = px_to_tile(cx, cy, W)
            c, r = int(np.floor(c)), int(np.floor(r))
            if not (0 <= r < WALKABLE.shape[0] and 0 <= c < WALKABLE.shape[1]) or not WALKABLE[r, c]:
                return False
        return all((cx - x) ** 2 + (cy - y) ** 2 >= (MIN_SEP * k) ** 2 for n2, x, y in pos if n2 == name)

    def add(name, sampler, tries):
        if cfg.real is not None and name not in cfg.real:
            return None  # --real: only classes with real cutouts (atlas sprites don't match the footage)
        for _ in range(tries):
            cx, cy = sampler()
            if ok(name, cx, cy):
                pos.append((name, cx, cy))
                units.append(make(name, cx, cy))
                return cx, cy
        return None

    n = rng.randint(cfg.min_units, cfg.max_units)
    units = []
    guard = 0
    while len(units) < n and guard < 200:
        guard += 1
        pool = [c for c in classes if (cfg.real is None or c in cfg.real) and c not in UI_CLASSES]
        name = rng.choices(pool, weights=[CLASS_WEIGHT.get(c, 1.0) for c in pool])[0]
        at = add(name, place, 30)
        if at is None:
            continue
        cx, cy = at
        for comp, lo, hi in COMPANIONS.get(name, []):  # spawns appear next to their parent
            if comp in sprites:
                for _ in range(rng.randint(lo, hi)):
                    add(comp, lambda: (cx + rng.gauss(0, 70 * k), cy + rng.gauss(0, 70 * k)), 10)
        if name in SWARM and rng.random() < 0.6:
            lo, hi, spread = SWARM[name]
            for _ in range(rng.randint(lo, hi)):
                add(name, lambda: (cx + rng.gauss(0, spread * k), cy + rng.gauss(0, spread * k)), 10)

    # deploy-cost drop ("-N", shown where a card was just played; spells too, so anywhere in the arena):
    # drawn above everything, no shadow, never moved by the occlusion pass
    if cfg.real is not None and "elixir_drop" in cfg.real and rng.random() < DROP_P:
        for _ in range(1 if rng.random() < 0.8 else 2):
            if units and rng.random() < 0.6:
                u = rng.choice(units)
                cx, cy = u[3] + u[2].shape[1] / 2 + rng.gauss(0, 25 * k), u[4] + rng.uniform(0, 0.5) * u[2].shape[0]
            else:
                cx, cy = rng.uniform(ARENA_X[0] * k, ARENA_X[1] * k), rng.uniform(ARENA_Y[0] * k, ARENA_Y[1] * k)
            units.append(make("elixir_drop", cx, cy))

    if fx is not None:
        # --fx: force occlusion. For a share of units, put another ground unit just below it (drawn on
        # top, since lower on screen = in front) or a flying unit right over it.
        ground = [c for c in classes if c not in cfg.flying and c not in cfg.buildings and c not in UI_CLASSES]
        for name, cx, cy in list(pos):
            if rng.random() > cfg.occlude_p:
                continue
            h_t = (cfg.sizes.get(name) or 120) * k
            occ = rng.choice(sorted(c for c in cfg.flying if c in sprites)) if rng.random() < 0.25 else rng.choice(ground)
            dy = rng.uniform(0.0, 0.25) * h_t if occ in cfg.flying else rng.uniform(0.25, 0.6) * h_t
            add(occ, lambda: (cx + rng.gauss(0, 0.3 * h_t), cy + dy), 15)
        spots = lambda: (rng.uniform(ARENA_X[0], ARENA_X[1]) * k, rng.uniform(ARENA_Y[0], ARENA_Y[1]) * k)
        fx.ground(img, rng, k, spots)

    labels = []
    layers = []   # (alpha, x, y) of everything pasted after the units start, in draw order
    drawn = []    # (name, alpha, x, y, layer index, team) per unit
    # ground units first (lower on screen = drawn on top), then air units above all ground units, as in game
    for cy, name, crop, x, y, team, ub in sorted(units, key=lambda u: (u[1] in UI_CLASSES, u[1] in cfg.flying, u[0])):
        a = crop[..., 3].astype(np.float32) / 255
        bgr = crop[..., :3].astype(np.float32)
        if ub is None:
            bgr = np.clip(bgr * rng.uniform(0.85, 1.15) + rng.uniform(-12, 12), 0, 255)
            body = a
        else:  # real pixels: keep the colours; the body is the unit box part (the rest is its badge / bar)
            body = np.zeros_like(a)
            body[ub[1]:ub[3], ub[0]:ub[2]] = a[ub[1]:ub[3], ub[0]:ub[2]]
        if name not in UI_CLASSES:
            add_shadow(img, body, x, y, name in cfg.flying, k)
        alpha_paste(img, bgr, a, x, y)
        drawn.append((name, body, x, y, len(layers), team))
        layers.append((a, x, y))
        if ub is None or len(ub) == 5:
            h, w = a.shape
            badge_layer = draw_badge_and_bar(img, x, y, w, team, k, rng, hud, name in cfg.buildings, BAR_P.get(name, 0.5))
            layers.append(badge_layer)

    if fx is not None:
        fx_units = [(n_, x + a.shape[1] / 2, y + a.shape[0] / 2, a.shape[1], a.shape[0], t)
                    for n_, a, x, y, _, t in drawn]
        fx.overlay(img, layers, fx_units, k, rng, spots)

    for name, a, x, y, li, _team in drawn:
        # tight YOLO box of the whole unit (amodal: also the parts hidden behind other units/effects),
        # clipped to the frame; dropped when too little of it is still visible
        ys, xs = np.nonzero(a > 0.3)
        if len(xs) == 0:
            continue
        bx0, by0 = max(0, x + xs.min()), max(0, y + ys.min())
        bx1, by1 = min(W, x + xs.max() + 1), min(H, y + ys.max() + 1)
        if (bx1 - bx0) * (by1 - by0) < 0.4 * (np.ptp(xs) + 1) * (np.ptp(ys) + 1):
            continue  # mostly off-frame
        if fx is not None:
            vis = visible_fraction(a, x, y, layers[li + 1:], W, H)
            if vis < cfg.min_vis:
                continue
        labels.append((classes.index(name), (bx0 + bx1) / 2 / W, (by0 + by1) / 2 / H,
                       (bx1 - bx0) / W, (by1 - by0) / H))

    # whole-frame jitter + video-compression-like blur/noise
    img = cv2.convertScaleAbs(img, alpha=rng.uniform(0.92, 1.08), beta=rng.uniform(-8, 8))
    if rng.random() < 0.4:
        img = cv2.GaussianBlur(img, (3, 3), 0)
    return img, labels


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--sliced", default="bodies", help="bodies/ from build_bodies.py (or raw sliced/)")
    p.add_argument("--bg", default="arena_bg.png")
    p.add_argument("--body-groups", default="", help="only for raw sliced/: body_groups.json")
    p.add_argument("--sizes", default="sizes.json")
    p.add_argument("--flying", default="flying.json")
    p.add_argument("--buildings", default="buildings.json", help='e.g. ["inferno_tower"]: always show an HP bar')
    p.add_argument("--hud", default=str(HUD_DIR), help="folder with badge_red.png / badge_blue.png")
    p.add_argument("--bg-dir", default="", help="real backgrounds (build_backgrounds.py), e.g. backgrounds/images")
    p.add_argument("--real-bg-frac", type=float, default=0.7, help="share of frames on a real background")
    p.add_argument("--out", default="synth_ds")
    p.add_argument("--n", type=int, default=4000)
    p.add_argument("--val-frac", type=float, default=0.1)
    p.add_argument("--min-units", type=int, default=3)
    p.add_argument("--max-units", type=int, default=14)
    p.add_argument("--global-scale", type=float, default=1.0,
                   help="sprite scale at 1180-wide frames for troops not in sizes.json")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--preview", action="store_true", help="draw labelled boxes on the images")
    p.add_argument("--real", default="", help="real_cutouts/ (cut_real_units.py): use units cut from footage")
    p.add_argument("--fx", action="store_true", help="battle effects + forced occlusion (synth_fx.py)")
    p.add_argument("--occlude-p", type=float, default=0.6, help="--fx: share of units that get an occluder")
    p.add_argument("--min-vis", type=float, default=0.2, help="--fx: drop labels of units less visible than this")
    cfg = p.parse_args()

    def rd(f, default):
        """Read an optional JSON config; tolerate empty files and pasted ``` fences."""
        if not f or not Path(f).is_file():
            return default
        text = "\n".join(l for l in Path(f).read_text().splitlines() if not l.strip().startswith("```")).strip()
        if not text:
            return default
        try:
            return json.loads(text)
        except json.JSONDecodeError as e:
            raise SystemExit(f"{f} isn't valid JSON ({e.msg}, line {e.lineno}). "
                             f'Expected e.g. {{"giant": 250}} for sizes, ["bats"] for flying.')

    cfg.sizes, cfg.flying = rd(cfg.sizes, {}), set(rd(cfg.flying, []))
    cfg.buildings = set(rd(cfg.buildings, []))
    sprites = load_sprites(cfg.sliced, rd(cfg.body_groups, {}))
    if not sprites:
        raise SystemExit(f"no sprites found under {cfg.sliced}/ - run review_sheets.py then build_bodies.py")
    cfg.real = load_real_cutouts(cfg.real) if cfg.real else None
    if cfg.real is not None:
        # class list stays the detector's full list; classes with no real cutout yet fall back to atlas sprites
        print("real cutouts:", ", ".join(f"{c}({len(v)})" for c, v in sorted(cfg.real.items())))
    classes = sorted(sprites)
    # real-only classes go after the atlas ones so existing class ids (real_val, trained models) don't move
    classes += sorted(c for c in (cfg.real or {}) if c not in sprites)
    cfg.median_h = {c: float(np.median([s.shape[0] for s in sprites[c]])) for c in classes if c in sprites}
    print("classes:", ", ".join(f"{c}({len(sprites.get(c) or cfg.real[c])})" for c in classes))

    hud = {t: cv2.imread(str(Path(cfg.hud) / f"badge_{t}.png"), cv2.IMREAD_UNCHANGED) for t in ("red", "blue")}
    if any(v is None or v.shape[2] != 4 for v in hud.values()):
        raise SystemExit(f"need {cfg.hud}/badge_red.png and badge_blue.png (RGBA)")
    hud["tint"] = cv2.imread(str(Path(cfg.hud) / "tint_mask.png"), cv2.IMREAD_GRAYSCALE)  # optional
    bg = cv2.imread(cfg.bg)
    if bg is None:
        raise SystemExit(f"can't read background {cfg.bg}")
    real_bgs = sorted(Path(cfg.bg_dir).glob("*.jpg")) if cfg.bg_dir else []
    print(f"{len(real_bgs)} real backgrounds")
    rng = random.Random(cfg.seed)
    fx = None
    if cfg.fx:
        from synth_fx import FX
        fx = FX()
        print("effects:", ", ".join(f"{n}({len(v)})" for n, v in {**fx.atlas, **fx.seq}.items()))
    out = Path(cfg.out)
    for split in ("train", "val"):
        (out / "images" / split).mkdir(parents=True, exist_ok=True)
        (out / "labels" / split).mkdir(parents=True, exist_ok=True)

    n_val = int(cfg.n * cfg.val_frac)
    for i in range(cfg.n):
        split = "val" if i < n_val else "train"
        rb = cv2.imread(str(rng.choice(real_bgs))) if real_bgs and rng.random() < cfg.real_bg_frac else None
        img, labels = make_frame(bg, sprites, classes, cfg, rng, hud, rb, fx)
        if cfg.preview:
            H, W = img.shape[:2]
            for c, x, y, w, h in labels:
                p0 = (int((x - w / 2) * W), int((y - h / 2) * H))
                p1 = (int((x + w / 2) * W), int((y + h / 2) * H))
                cv2.rectangle(img, p0, p1, (0, 255, 0), 2)
                cv2.putText(img, classes[c], (p0[0], p1[1] + 18), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)
        stem = f"synth_{i:06d}"
        cv2.imwrite(str(out / "images" / split / f"{stem}.jpg"), img, [cv2.IMWRITE_JPEG_QUALITY, 88])
        (out / "labels" / split / f"{stem}.txt").write_text(
            "".join(f"{c} {x:.6f} {y:.6f} {w:.6f} {h:.6f}\n" for c, x, y, w, h in labels))
        if (i + 1) % 500 == 0:
            print(f"{i + 1}/{cfg.n}")

    (out / "data.yaml").write_text(
        f"path: {out.resolve()}\ntrain: images/train\nval: images/val\n"
        f"names:\n" + "".join(f"  {i}: {c}\n" for i, c in enumerate(classes)))
    (out / "classes.json").write_text(json.dumps(classes))
    print(f"wrote {cfg.n} images ({n_val} val) to {out}/")


if __name__ == "__main__":
    main()
