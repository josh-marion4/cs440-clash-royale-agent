"""Pick real gameplay frames for the validation set (step 3).

Scans frames/<video>/k*.jpg (keyframes, ~1 per 3 s), drops menus/VS screens
(frames far from the arena background), finds level badges, and picks N frames:
spread over both recordings, at least --gap keyframes apart, weighted towards
frames with more units. Red-tint (card held) frames keep their natural rate (~45%).

Usage:
    python vision/pick_val_frames.py [--n 150] [--out real_val]
Writes real_val/images/<video>_<frame>.jpg and real_val/frames.json
(badges per frame, reused by prelabel.py). Also frames/badges.json cache.
"""
import sys
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "vision"), str(ROOT / "tracking"), str(ROOT / "rl")]  # run from anywhere
import argparse
import json
import random
import shutil
from multiprocessing import Pool
from pathlib import Path

import cv2
import numpy as np

from rv_common import find_badges

BG_SMALL = None


def scan(f):
    global BG_SMALL
    cv2.setNumThreads(1)
    if BG_SMALL is None:
        BG_SMALL = cv2.resize(cv2.imread("arena_bg.png"), (295, 639)).astype(np.int16)
    small = cv2.imread(f, cv2.IMREAD_REDUCED_COLOR_4)
    d = np.abs(small.astype(np.int16) - BG_SMALL).max(2)[62:520]
    med = float(np.median(d))
    rec = {"f": f, "med": med}
    if med < 40:  # gameplay
        im = cv2.imread(f)
        rec["badges"] = [list(b) for b in find_badges(im)]
        # red deploy tint over enemy half: red channel raised vs green across y 400-1100
        reg = im[420:1100:8, 60:1120:8].astype(np.float32)
        bg = cv2.imread("arena_bg.png")[420:1100:8, 60:1120:8].astype(np.float32)
        rec["tint"] = bool((reg[..., 2] - bg[..., 2]).mean() > 18 and (reg[..., 1] - bg[..., 1]).mean() < 0)
    return rec


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--frames", default="frames")
    p.add_argument("--out", default="real_val")
    p.add_argument("--n", type=int, default=150)
    p.add_argument("--gap", type=int, default=3, help="min keyframes between picks")
    p.add_argument("--seed", type=int, default=0)
    a = p.parse_args()
    cache = Path(a.frames) / "badges.json"
    files = sorted(str(f) for f in Path(a.frames).glob("[A-Z]/k*.jpg"))
    if cache.exists():
        recs = json.loads(cache.read_text())
    else:
        with Pool(8) as pool:
            recs = pool.map(scan, files, chunksize=4)
        cache.write_text(json.dumps(recs))
    game = [r for r in recs if r["med"] < 40 and len(r.get("badges", [])) >= 1]
    rng = random.Random(a.seed)
    # weight: more badges -> likelier
    def w(r):
        return min(len(r["badges"]), 8)
    order = sorted(game, key=lambda r: -w(r) * rng.random())
    picked, used = [], {}
    per_video = a.n // 2
    for r in order:
        v = Path(r["f"]).parent.name
        k = int(Path(r["f"]).stem[1:])
        if sum(1 for q in picked if Path(q["f"]).parent.name == v) >= per_video:
            continue
        if any(abs(k - j) < a.gap for j in used.get(v, [])):
            continue
        picked.append(r)
        used.setdefault(v, []).append(k)
        if len(picked) >= a.n:
            break
    out = Path(a.out)
    (out / "images").mkdir(parents=True, exist_ok=True)
    for r in picked:
        name = f"{Path(r['f']).parent.name}_{Path(r['f']).stem}.jpg"
        shutil.copy(r["f"], out / "images" / name)
        r["name"] = name
    picked.sort(key=lambda r: r["name"])
    (out / "frames.json").write_text(json.dumps(picked, indent=1))
    nb = [len(r["badges"]) for r in picked]
    print(f"{len(game)} gameplay frames with units; picked {len(picked)}: "
          f"{sum(r['tint'] for r in picked)} tinted, badges/frame median {int(np.median(nb))}, total {sum(nb)}")


if __name__ == "__main__":
    main()
