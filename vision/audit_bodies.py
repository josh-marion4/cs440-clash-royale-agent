"""Contact sheets of body crops, for the step-1 asset audit.

All crops of one class are drawn at the same scale (so size outliers stand
out) on a checkerboard, labelled with their source crop number.

Usage:
    python -I vision/audit_bodies.py [--bodies bodies] [--n 20] [--all] [--only giant,witch]
Output: bodies/audit/<class>.png (random n) or <class>_all.png (--all).
"""
import argparse
import json
import random
from pathlib import Path

import cv2
import numpy as np



def checker(size):  # same as review_sheets.checker; inlined so this runs under python -I
    t = np.full((size, size, 3), 235, np.uint8)
    for y in range(0, size, 12):
        for x in range(0, size, 12):
            if (x // 12 + y // 12) % 2:
                t[y:y + 12, x:x + 12] = 205
    return t


def sheet(crops, labels, tile, cols):
    big = max(max(c.shape[:2]) for c in crops)
    s = (tile - 14) / big
    rows = (len(crops) + cols - 1) // cols
    out = np.full((rows * tile, cols * tile, 3), 255, np.uint8)
    for j, (c, lab) in enumerate(zip(crops, labels)):
        h, w = c.shape[:2]
        c = cv2.resize(c, (max(1, int(w * s)), max(1, int(h * s))), interpolation=cv2.INTER_AREA)
        t = checker(tile)
        y0, x0 = (tile - 12 - c.shape[0]) // 2, (tile - c.shape[1]) // 2
        al = c[..., 3:] / 255
        reg = t[y0:y0 + c.shape[0], x0:x0 + c.shape[1]]
        t[y0:y0 + c.shape[0], x0:x0 + c.shape[1]] = (c[..., :3] * al + reg * (1 - al)).astype(np.uint8)
        cv2.rectangle(t, (0, 0), (tile - 1, tile - 1), (180, 180, 180), 1)
        cv2.putText(t, lab, (3, tile - 3), cv2.FONT_HERSHEY_PLAIN, 0.8, (0, 0, 0), 1)
        r, q = divmod(j, cols)
        out[r * tile:(r + 1) * tile, q * tile:(q + 1) * tile] = t
    return out


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--bodies", default="bodies")
    p.add_argument("--n", type=int, default=20)
    p.add_argument("--all", action="store_true")
    p.add_argument("--only", default="")
    p.add_argument("--seed", type=int, default=0)
    a = p.parse_args()
    root = Path(a.bodies)
    (root / "audit").mkdir(exist_ok=True)
    only = set(filter(None, a.only.split(",")))
    rng = random.Random(a.seed)
    for cdir in sorted(d for d in root.iterdir() if d.is_dir() and d.name != "audit"):
        if only and cdir.name not in only:
            continue
        recs = json.loads((cdir / "index.json").read_text())
        pick = recs if a.all else rng.sample(recs, min(a.n, len(recs)))
        pick = sorted(pick, key=lambda r: r["idx"])
        crops = [cv2.cvtColor(cv2.imread(str(cdir / r["file"]), cv2.IMREAD_UNCHANGED), cv2.COLOR_BGRA2RGBA) for r in pick]
        labels = [f'{r["idx"]}' + ("r" if r.get("rot90") else "") for r in pick]
        tile, cols = (90, 16) if a.all else (160, 10)
        img = sheet(crops, labels, tile, cols)
        head = np.full((26, img.shape[1], 3), 255, np.uint8)
        cv2.putText(head, f"{cdir.name}: {len(pick)} of {len(recs)} crops, common scale", (6, 18),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 0, 0), 1)
        fn = root / "audit" / f"{cdir.name}{'_all' if a.all else ''}.png"
        cv2.imwrite(str(fn), cv2.cvtColor(np.vstack([head, img]), cv2.COLOR_RGB2BGR))
        print(fn, len(recs))


if __name__ == "__main__":
    main()
