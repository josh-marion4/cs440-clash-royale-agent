"""Slice every troop atlas in a folder and build a visual review page per troop.

Many sheets hold more than one kind of piece: whole-body frames, separately
drawn parts (heads, baskets, bombs) and red/blue team-colour layers. So the
crops for each sheet are grouped by size and colour, and the review shows
up to N random samples from every group. That way you can check both that
the slicing is clean and which group is the actual troop body.

Usage:
    python vision/review_sheets.py SHEETS_DIR OUT_DIR [--samples 5] [--seed 0]

Output:
    OUT_DIR/<troop>/              sliced crops + index.json (with "group" field)
    OUT_DIR/review/<troop>.png    one row per group, N random samples each
    OUT_DIR/review/summary.txt    crop and group counts for every sheet
"""
import sys
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "vision"), str(ROOT / "tracking"), str(ROOT / "rl")]  # run from anywhere
import argparse
import json
import random
import re
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score

from slice_atlas import slice_atlas

TILE = 120          # review tile size in px
MAX_GROUPS = 6
SMALL_SHEET = 12   # sheets with this many crops or fewer: show every crop


def troop_name(path):
    # chr_bats_0.sctx.png -> bats ; chr_snowman_1.sctx.png -> snowman_1
    stem = Path(path).name.split(".")[0]
    stem = re.sub(r"^chr_", "", stem)
    return re.sub(r"_0$", "", stem)


def crop_features(crop):
    """log-area plus mean colour (Lab) of the visible pixels."""
    a = crop[..., 3] > 128
    rgb = crop[..., :3][a].reshape(-1, 1, 3).astype(np.uint8)
    lab = cv2.cvtColor(rgb, cv2.COLOR_RGB2LAB).reshape(-1, 3).mean(0)
    return np.array([np.log(max(a.sum(), 1)) * 12, lab[1], lab[2]])


def group_crops(feats):
    """KMeans with k chosen by silhouette; k=1 when everything is alike."""
    n = len(feats)
    if n <= SMALL_SHEET:  # too few crops to cluster reliably; review shows them all
        return np.zeros(n, int)
    X = (feats - feats.mean(0)) / (feats.std(0) + 1e-6)
    best_k, best_s, best_lab = 1, 0.5, np.zeros(n, int)  # need s>0.5 to split
    for k in range(2, min(MAX_GROUPS, n - 1) + 1):
        lab = KMeans(k, n_init=10, random_state=0).fit_predict(X)
        s = silhouette_score(X, lab)
        if s > best_s:
            best_k, best_s, best_lab = k, s, lab
    # order groups largest-piece-first so group 0 is usually the body
    order = sorted(range(best_k), key=lambda g: -feats[best_lab == g, 0].mean())
    remap = {g: i for i, g in enumerate(order)}
    return np.array([remap[g] for g in best_lab])


def checker(size):
    t = np.full((size, size, 3), 235, np.uint8)
    for y in range(0, size, 12):
        for x in range(0, size, 12):
            if (x // 12 + y // 12) % 2:
                t[y:y + 12, x:x + 12] = 205
    return t


def tile(crop):
    h, w = crop.shape[:2]
    s = min((TILE - 8) / max(h, w), 4.0)  # upscale small pieces, max 4x
    c = cv2.resize(crop, (max(1, int(w * s)), max(1, int(h * s))), interpolation=cv2.INTER_NEAREST)
    t = checker(TILE)
    y0, x0 = (TILE - c.shape[0]) // 2, (TILE - c.shape[1]) // 2
    a = c[..., 3:] / 255
    region = t[y0:y0 + c.shape[0], x0:x0 + c.shape[1]]
    t[y0:y0 + c.shape[0], x0:x0 + c.shape[1]] = (c[..., :3] * a + region * (1 - a)).astype(np.uint8)
    cv2.rectangle(t, (x0 - 1, y0 - 1), (x0 + c.shape[1], y0 + c.shape[0]), (0, 160, 0), 1)
    return t, s


def build_review(name, crops, recs, groups, n_samples, rng, out_png):
    label_w = 190
    rows = []
    for g in range(groups.max() + 1):
        idx = [i for i in range(len(recs)) if groups[i] == g]
        k = len(idx) if len(recs) <= SMALL_SHEET else min(n_samples, len(idx))
        pick = sorted(rng.sample(idx, k))
        row = np.full((TILE, label_w + TILE * max(n_samples, k), 3), 255, np.uint8)
        img = Image.fromarray(row)
        d = ImageDraw.Draw(img)
        areas = [recs[i]["area"] for i in idx]
        sizes = [f'{recs[i]["w"]}x{recs[i]["h"]}' for i in idx]
        d.text((8, 10), f"group {g}", fill=(0, 0, 0))
        d.text((8, 30), f"{len(idx)} crops", fill=(0, 0, 0))
        d.text((8, 50), f"median area {int(np.median(areas))}", fill=(80, 80, 80))
        d.text((8, 70), f"e.g. {sizes[0]} px", fill=(80, 80, 80))
        row = np.array(img)
        for j, i in enumerate(pick):
            t, s = tile(crops[i])
            cv2.putText(t, recs[i]["file"].rsplit("_", 1)[-1][:-4], (3, TILE - 5),
                        cv2.FONT_HERSHEY_PLAIN, 0.8, (0, 0, 0), 1)
            if s > 1.01:
                cv2.putText(t, f"x{s:.1f}", (TILE - 34, 12), cv2.FONT_HERSHEY_PLAIN, 0.8, (0, 0, 160), 1)
            row[:, label_w + j * TILE: label_w + (j + 1) * TILE] = t
        rows.append(row)
        rows.append(np.full((4, row.shape[1], 3), 255, np.uint8))
    width = max(r.shape[1] for r in rows)
    rows = [np.pad(r, ((0, 0), (0, width - r.shape[1]), (0, 0)), constant_values=255) for r in rows]
    head = Image.new("RGB", (width, 28), "white")
    ImageDraw.Draw(head).text((8, 8), f"{name}: {len(recs)} crops in {groups.max() + 1} group(s)", fill=(0, 0, 0))
    Image.fromarray(np.vstack([np.array(head)] + rows)).save(out_png)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("sheets_dir")
    p.add_argument("out_dir")
    p.add_argument("--samples", type=int, default=5)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--rel-min-area", type=float, default=0.005,
                   help="drop blobs smaller than this fraction of the sheet's largest blob")
    a = p.parse_args()

    out = Path(a.out_dir)
    (out / "review").mkdir(parents=True, exist_ok=True)
    rng = random.Random(a.seed)
    summary = []
    for sheet in sorted(Path(a.sheets_dir).glob("*.png")):
        name = troop_name(sheet)
        tdir = out / name
        # first pass: find the largest blob so the noise cutoff scales with resolution
        recs = slice_atlas(sheet, tdir, min_area=10)
        big = max(r["area"] for r in recs)
        cutoff = max(10, int(a.rel_min_area * big))
        for f in tdir.glob("*.png"):
            f.unlink()
        recs = slice_atlas(sheet, tdir, min_area=cutoff)
        crops = [np.array(Image.open(tdir / r["file"]).convert("RGBA")) for r in recs]
        groups = group_crops(np.array([crop_features(c) for c in crops]))
        for r, g in zip(recs, groups):
            r["group"] = int(g)
        (tdir / "index.json").write_text(json.dumps(recs, indent=1))
        build_review(name, crops, recs, groups, a.samples, rng, out / "review" / f"{name}.png")
        line = f"{name:24s} {len(recs):4d} crops  groups: " + ", ".join(
            f"g{g}={int((groups == g).sum())}" for g in range(groups.max() + 1))
        summary.append(line)
        print(line)
    (out / "review" / "summary.txt").write_text("\n".join(summary) + "\n")


if __name__ == "__main__":
    main()
