"""Real match frames with their units erased -> backgrounds for generate_synth (--bg-dir).

Why: the detector scores 0.99 on synthetic val but 0.54 on real frames. Real frames have clutter
the clean arena_bg.png lacks (spell effects, elixir splats, "+0.5" popups, scorch marks, tower
rubble, the x2/x3 HUD, the card hand). Pasting synthetic units onto real frames teaches that
clutter as background.

How: for each battle-view keyframe in frames/A, frames/B (skipping +-2 keyframes around every
real_val frame, so the test set stays unseen), find every unit by
  * level badges (frames/badges.json cache, rv_common.find_badges_fast otherwise): erase a
    region below the badge big enough for a Giant/building, and
  * the current detector (best.pt, conf >= 0.05): erase its box, enlarged,
then paste arena_bg.png over those regions (feathered; red deploy tint re-applied when the
frame is tinted). Anything missed would become an unlabelled unit = label noise, so
    python -I vision/build_backgrounds.py --check
runs the same erasure on the 150 labelled real_val frames and reports how many true boxes
would have survived (the gate), and writes sheets to backgrounds/check/.

    .venv/bin/python -I vision/build_backgrounds.py [--weights yolo_results/synth/weights/best.pt]
"""
import argparse
import json
import re
import sys
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "vision"), str(ROOT / "tracking"), str(ROOT / "rl")]  # run from anywhere
from rv_common import find_badges_fast, load_badges  # noqa: E402
from tower_hp import battle_view  # noqa: E402

ARENA_Y = (250, 2080)
BADGE_W, BADGE_H = 33, 37
# region erased per badge (relative to badge top-left): covers a Giant / X-Bow / Inferno below it
BADGE_RECT = (-110, -20, 145, 290)
TINT_BGR = np.array((26, 18, 219), np.float32)


def arena_diff(frame, bg):
    """Median per-pixel |frame - arena_bg| over the arena at low res: battle frames ~20-80
    (tinted ones are higher), menus / end screens / replay view > 100."""
    a = cv2.resize(frame[ARENA_Y[0]:ARENA_Y[1]], (59, 92)).astype(int)
    b = cv2.resize(bg[ARENA_Y[0]:ARENA_Y[1]], (59, 92)).astype(int)
    return float(np.median(np.abs(a - b).sum(2)))


def tint_strength(frame, bg, tmask):
    """Least-squares fit of frame = bg*(1-a*t) + red*a*t over tint-mask pixels -> a (0 = none, 1 = full)."""
    m = tmask > 0.3
    t = tmask[m][:, None]
    f, b = frame[m].astype(np.float32), bg[m].astype(np.float32)
    d = (TINT_BGR - b) * t
    return float(np.clip(((f - b) * d).sum() / ((d * d).sum() + 1e-6), 0, 1.5))


def erase_mask(frame, badges, dets, shape):
    H, W = shape
    m = np.zeros((H, W), np.uint8)
    for _, x, y, *_ in badges:
        x0, y0, x1, y1 = x + BADGE_RECT[0], y + BADGE_RECT[1], x + BADGE_RECT[2], y + BADGE_RECT[3]
        cv2.rectangle(m, (int(x0), int(y0)), (int(x1), int(y1)), 255, -1)
    for x0, y0, x1, y1 in dets:
        w, h = x1 - x0, y1 - y0
        cv2.rectangle(m, (int(x0 - 0.3 * w - 15), int(y0 - 0.3 * h - 40)), (int(x1 + 0.3 * w + 15), int(y1 + 0.3 * h + 15)), 255, -1)
    m[:ARENA_Y[0]] = 0
    m[ARENA_Y[1]:] = 0
    return m


def erase(frame, m, bg, tmask):
    a = tint_strength(frame, bg, tmask)
    src = bg.astype(np.float32)
    if a > 0.2:
        t = (tmask * a)[..., None]
        src = src * (1 - t) + TINT_BGR * t
    f = cv2.GaussianBlur(m.astype(np.float32) / 255, (0, 0), 6)[..., None]
    f = np.maximum(f, (m > 0)[..., None] * 1.0)  # fully replace inside, feather outside
    return (frame * (1 - f) + src * f).astype(np.uint8)


class Finder:
    def __init__(self, weights, conf):
        from ultralytics import YOLO
        self.m, self.conf, self.tpl = YOLO(weights), conf, load_badges()
        cache = ROOT / "frames/badges.json"
        self.cache = {r["f"]: r["badges"] for r in json.loads(cache.read_text()) if "badges" in r} if cache.exists() else {}

    def __call__(self, frame, key=None):
        badges = self.cache.get(key) if key else None
        if badges is None:
            badges = find_badges_fast(frame, self.tpl)
        r = self.m.predict(frame, conf=self.conf, imgsz=1280, verbose=False, device="mps")[0]
        return badges, r.boxes.xyxy.tolist()


def check(finder, bg, tmask, out):
    """Gate: erase on labelled frames; a true box 'survives' if <70% of it was erased."""
    names = [l.strip() for l in (ROOT / "real_val/classes.txt").read_text().split("\n") if l.strip()]
    tot, surv = {}, {}
    sheets = []
    for img in sorted((ROOT / "real_val/images").glob("*.jpg")):
        fr = cv2.imread(str(img))
        H, W = fr.shape[:2]
        badges, dets = finder(fr)
        m = erase_mask(fr, badges, dets, (H, W))
        lab = ROOT / "real_val/labels" / (img.stem + ".txt")
        for line in lab.read_text().split("\n"):
            p = line.split()
            if len(p) != 5:
                continue
            c, x, y, w, h = int(p[0]), *map(float, p[1:])
            x0, y0, x1, y1 = int((x - w / 2) * W), int((y - h / 2) * H), int((x + w / 2) * W), int((y + h / 2) * H)
            cov = (m[max(0, y0):y1, max(0, x0):x1] > 0).mean()
            n = names[c]
            tot[n] = tot.get(n, 0) + 1
            if cov < 0.7:
                surv[n] = surv.get(n, 0) + 1
        if len(sheets) < 12:
            e = erase(fr, m, bg, tmask)
            sheets.append(np.hstack([cv2.resize(fr, (295, 639)), cv2.resize(e, (295, 639))]))
    print(f"{'class':24s} {'true':>5s} {'survive':>8s}")
    for n in sorted(tot):
        print(f"  {n:22s} {tot[n]:5d} {surv.get(n, 0):8d}")
    print(f"TOTAL {sum(tot.values())} true boxes, {sum(surv.values())} would survive erasure "
          f"({sum(surv.values()) / sum(tot.values()):.1%})")
    out.mkdir(parents=True, exist_ok=True)
    for i in range(0, len(sheets), 4):
        cv2.imwrite(str(out / f"check_{i // 4}.jpg"), np.hstack(sheets[i:i + 4]), [cv2.IMWRITE_JPEG_QUALITY, 85])


def main():
    a = argparse.ArgumentParser()
    a.add_argument("--weights", default=str(ROOT / "yolo_results/synth/weights/best.pt"))
    a.add_argument("--conf", type=float, default=0.05)
    a.add_argument("--out", default=str(ROOT / "backgrounds"))
    a.add_argument("--check", action="store_true")
    a.add_argument("--max", type=int, default=0)
    a = a.parse_args()
    bg = cv2.imread(str(ROOT / "arena_bg.png"))
    tmask = cv2.imread(str(ROOT / "hud/tint_mask.png"), cv2.IMREAD_GRAYSCALE).astype(np.float32) / 255
    finder = Finder(a.weights, a.conf)
    out = Path(a.out)
    if a.check:
        return check(finder, bg, tmask, out / "check")
    # keyframes near real_val frames are excluded (test set must stay unseen)
    held = set()
    for p in (ROOT / "real_val/images").glob("*.jpg"):
        v, k = re.match(r"([AB])_k(\d+)", p.stem).groups()
        held |= {(v, int(k) + d) for d in range(-2, 3)}
    (out / "images").mkdir(parents=True, exist_ok=True)
    n = skipped = 0
    for v in ("A", "B"):
        for f in sorted((ROOT / "frames" / v).glob("k*.jpg")):
            if (v, int(f.stem[1:])) in held:
                continue
            fr = cv2.imread(str(f))
            if fr is None or fr.shape[:2] != bg.shape[:2] or not battle_view(fr) or arena_diff(fr, bg) > 100:
                skipped += 1
                continue
            badges, dets = finder(fr, key=f"frames/{v}/{f.name}")
            e = erase(fr, erase_mask(fr, badges, dets, fr.shape[:2]), bg, tmask)
            cv2.imwrite(str(out / "images" / f"{v}_{f.stem}.jpg"), e, [cv2.IMWRITE_JPEG_QUALITY, 92])
            n += 1
            if a.max and n >= a.max:
                break
            if n % 100 == 0:
                print(n, flush=True)
    print(f"wrote {n} backgrounds to {out / 'images'} ({skipped} non-battle frames skipped, {len(held)} held-out keys)")


if __name__ == "__main__":
    main()
