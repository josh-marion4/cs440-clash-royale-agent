"""Slice a Clash Royale .sctx sprite atlas PNG into individual sprite crops.

No atlas metadata needed: sprites are found as connected blobs in the alpha
channel. A small dilation merges detached parts (wing tips, weapons) into the
body they belong to.

Usage:
    python vision/slice_atlas.py chr_bats_0.sctx.png out_dir/ [--alpha 128] [--merge 1] [--min-area 300]

Defaults were tuned on a downscaled copy; on the full-res atlas scale
--min-area up (roughly by the square of the size ratio).
"""
import argparse
import json
from pathlib import Path

import cv2
import numpy as np
from scipy.ndimage import grey_dilation
from PIL import Image


def slice_atlas(path, out_dir, alpha_thresh=128, merge_px=1, min_area=300, halo_px=2):
    im = np.array(Image.open(path).convert("RGBA"))
    alpha = im[..., 3]
    mask = (alpha > alpha_thresh).astype(np.uint8)

    # Merge pieces that sit within merge_px of each other.
    if merge_px > 0:
        k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * merge_px + 1,) * 2)
        grouped = cv2.dilate(mask, k)
    else:
        grouped = mask

    n, labels, stats, _ = cv2.connectedComponentsWithStats(grouped, connectivity=8)
    # Seeds come from solid pixels only (faint halos/shadow ticks bridge sprites).
    # Grow each label a few px into the soft anti-aliased edge so it isn't clipped.
    labels = np.where(mask > 0, labels, 0).astype(np.int32)
    soft = alpha > 0
    for _ in range(halo_px):
        grown = grey_dilation(labels, size=3)
        labels = np.where((labels == 0) & soft, grown, labels)
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    name = Path(path).name.split(".")[0]

    records = []
    for i in range(1, n):
        x, y, w, h, _ = stats[i]
        x, y = max(0, x - halo_px), max(0, y - halo_px)
        w = min(im.shape[1] - x, w + 2 * halo_px); h = min(im.shape[0] - y, h + 2 * halo_px)
        region = labels[y:y + h, x:x + w] == i
        area = int(region.sum())
        if area < min_area:
            continue
        crop = im[y:y + h, x:x + w].copy()
        crop[..., 3] = np.where(region, crop[..., 3], 0)  # drop neighbours' pixels
        fn = f"{name}_{len(records):03d}.png"
        Image.fromarray(crop).save(out / fn)
        records.append({"file": fn, "x": int(x), "y": int(y), "w": int(w), "h": int(h), "area": area})

    # Reading order: top-to-bottom rows, then left-to-right.
    (out / "index.json").write_text(json.dumps(records, indent=1))
    return records


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("atlas")
    p.add_argument("out_dir")
    p.add_argument("--alpha", type=int, default=128, help="alpha cutoff for solid pixels")
    p.add_argument("--merge", type=int, default=1, help="px gap to bridge within one sprite")
    p.add_argument("--min-area", type=int, default=300, help="drop blobs smaller than this")
    a = p.parse_args()
    recs = slice_atlas(a.atlas, a.out_dir, a.alpha, a.merge, a.min_area)
    areas = sorted(r["area"] for r in recs)
    print(f"{len(recs)} sprites -> {a.out_dir}  (area min/median/max: "
          f"{areas[0]}/{areas[len(areas)//2]}/{areas[-1]})")
