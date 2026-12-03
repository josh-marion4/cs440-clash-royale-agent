"""Step-2 gate: real unit next to synthetic crops of its class at the sizes.json scale.

For each class: a window from a real frame (from size_refs.json) and three random
body crops pasted on arena grass at the calibrated size, all at one zoom, so the
sizes can be compared by eye. Classes without a real reference show synthetic only.

Usage:
    python -I vision/check_sizes.py [--out size_check.jpg]
"""
import argparse
import json
import random
from pathlib import Path

import cv2
import numpy as np


def to_red(im):
    """Swap team blue (hue 95-115) for team red, as enemy units look in footage."""
    hsv = cv2.cvtColor(im[..., :3], cv2.COLOR_BGR2HSV)
    m = (hsv[..., 0] >= 95) & (hsv[..., 0] <= 115) & (hsv[..., 1] > 80)
    hsv[..., 0] = np.where(m, (hsv[..., 0].astype(int) + 72) % 180, hsv[..., 0])
    out = im.copy()
    out[..., :3] = cv2.cvtColor(hsv, cv2.COLOR_HSV2BGR)
    return out


def paste(dst, t, x, y):
    h, w = min(t.shape[0], dst.shape[0] - y), min(t.shape[1], dst.shape[1] - x)
    t = t[:h, :w]
    a = t[..., 3:] / 255.0
    dst[y:y + h, x:x + w] = (t[..., :3] * a + dst[y:y + h, x:x + w] * (1 - a)).astype(np.uint8)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--bodies", default="bodies")
    p.add_argument("--sizes", default="sizes.json")
    p.add_argument("--refs", default="size_refs.json")
    p.add_argument("--bg", default="arena_bg.png")
    p.add_argument("--out", default="size_check.jpg")
    p.add_argument("--seed", type=int, default=0)
    a = p.parse_args()
    sizes = json.loads(Path(a.sizes).read_text())
    refs = json.loads(Path(a.refs).read_text()) if Path(a.refs).exists() else {}
    grass = cv2.imread(a.bg)[1250:1500, 420:760]
    rng = random.Random(a.seed)
    WIN = 320
    rows = []
    for c in sorted(sizes):
        recs = json.loads((Path(a.bodies) / c / "index.json").read_text())
        ims = [cv2.imread(str(Path(a.bodies) / c / r["file"]), cv2.IMREAD_UNCHANGED) for r in recs]
        med = float(np.median([im.shape[0] for im in ims]))
        s = sizes[c] / med
        ref = refs.get(c)
        cells = []
        if ref:
            fr = cv2.imread(ref["f"])
            pad = cv2.copyMakeBorder(fr, WIN, WIN, WIN, WIN, cv2.BORDER_CONSTANT)
            x0, y0 = ref["cx"] - WIN // 2 + WIN, ref["ty"] + WIN
            cells.append(pad[y0:y0 + WIN, x0:x0 + WIN].copy())
        else:
            cell = np.full((WIN, WIN, 3), 60, np.uint8)
            cv2.putText(cell, "no real ref", (60, WIN // 2), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (255, 255, 255), 2)
            cells.append(cell)
        red = bool(ref and ref.get("team") == "red")
        for im in rng.sample(ims, min(3, len(ims))):
            if red and c != "balloon":
                im = to_red(im)
            t = cv2.resize(im, None, fx=s, fy=s, interpolation=cv2.INTER_AREA if s < 1 else cv2.INTER_LINEAR)
            cell = cv2.resize(grass, (WIN, WIN))
            paste(cell, t, max(0, (WIN - t.shape[1]) // 2), 20)
            cells.append(cell)
        row = np.hstack(cells)
        lab = np.full((30, row.shape[1], 3), 255, np.uint8)
        src = f'{ref["f"]}' if ref else "-"
        cv2.putText(lab, f"{c}: {sizes[c]:.0f}px (scale {s:.2f})   real: {src}", (6, 21),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 0), 1)
        rows.append(np.vstack([lab, row]))
    W = max(r.shape[1] for r in rows)
    img = np.vstack([np.pad(r, ((0, 0), (0, W - r.shape[1]), (0, 0)), constant_values=255) for r in rows])
    cv2.imwrite(a.out, img, [cv2.IMWRITE_JPEG_QUALITY, 88])
    print(a.out, img.shape)


if __name__ == "__main__":
    main()
