"""Step-3 gate for the corrected real_val labels.

    python -I vision/check_labels.py            # overlays + sheets -> real_val/gate/, flags, stats

- Draws every YOLO box (class name, team colour) on its frame -> real_val/gate/<name>.jpg and
  contact sheets of 12 frames (real_val/gate/sheet_NN.jpg).
- Flags for a human to look at (nothing is changed): near-duplicate boxes (IoU > 0.8), boxes
  outside the arena, boxes far from their class's median size, and team-class boxes with no
  badge of that team's colour near their top (possible class / team mix-up).
- Pre-label accuracy vs the corrected labels (IoU >= 0.5): precision, recall, class accuracy.
- Real median box height per class vs sizes.json (generate_synth sizes the median-height crop).
"""
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "vision"), str(ROOT / "tracking"), str(ROOT / "rl")]  # run from anywhere
from rv_common import ARENA_Y, TEAM_CLASSES  # noqa: E402

RV = ROOT / "real_val"
NAMES = (RV / "classes.txt").read_text().split()
TEAM = {c: t for t, cs in TEAM_CLASSES.items() for c in cs}
COL = {"red": (60, 60, 240), "blue": (240, 160, 40)}


def load_labels(w=1180, h=2556):
    out = {}
    for f in sorted((RV / "labels").glob("*.txt")):
        if f.name == "labels.txt":
            continue
        boxes = []
        for line in f.read_text().split("\n"):
            if line.strip():
                k, cx, cy, bw, bh = line.split()
                cx, cy, bw, bh = float(cx) * w, float(cy) * h, float(bw) * w, float(bh) * h
                boxes.append((NAMES[int(k)], [cx - bw / 2, cy - bh / 2, bw, bh]))
        out[f.stem] = boxes
    return out


def iou(a, b):
    ax1, ay1, bx1, by1 = a[0] + a[2], a[1] + a[3], b[0] + b[2], b[1] + b[3]
    iw = max(0, min(ax1, bx1) - max(a[0], b[0])); ih = max(0, min(ay1, by1) - max(a[1], b[1]))
    i = iw * ih
    return i / (a[2] * a[3] + b[2] * b[3] - i + 1e-9)


def main():
    labels = load_labels()
    fj = json.loads((RV / "frames.json").read_text())
    badges = {}
    for r in fj:
        key = Path(r["name"]).stem
        badges[key] = r.get("badges", [])
    gate = RV / "gate"
    gate.mkdir(exist_ok=True)
    heights = defaultdict(list)
    for name, boxes in labels.items():
        for c, b in boxes:
            heights[c].append(b[3])
    med_h = {c: float(np.median(v)) for c, v in heights.items()}
    flags = []
    tiles = []
    for name, boxes in labels.items():
        im = cv2.imread(str(RV / "images" / f"{name}.jpg"))
        for i, (c, b) in enumerate(boxes):
            x, y, w, h = map(int, b)
            col = COL[TEAM.get(c, "red")]
            cv2.rectangle(im, (x, y), (x + w, y + h), col, 3)
            cv2.putText(im, c.replace("building_", "b_"), (x, max(20, y - 6)), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 0), 4)
            cv2.putText(im, c.replace("building_", "b_"), (x, max(20, y - 6)), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 1)
            for j in range(i + 1, len(boxes)):
                if iou(b, boxes[j][1]) > 0.8:
                    flags.append((name, "duplicate", c, boxes[j][0], [x, y, w, h]))
            if y + h < ARENA_Y[0] or y > ARENA_Y[1]:
                flags.append((name, "outside arena", c, None, [x, y, w, h]))
            r = h / med_h[c]
            if r < 0.5 or r > 1.9:
                flags.append((name, f"size x{r:.2f} of class median", c, None, [x, y, w, h]))
            bs = badges.get(name, [])
            if bs:
                near = [bt for bt, bx, by, *_ in bs if x - 60 <= bx <= x + w + 20 and y - 80 <= by <= y + min(h, 120)]
                if near and TEAM.get(c) not in near:
                    flags.append((name, f"badge team {near} vs class team {TEAM.get(c)}", c, None, [x, y, w, h]))
        cv2.imwrite(str(gate / f"{name}.jpg"), im[ARENA_Y[0]:ARENA_Y[1]], [cv2.IMWRITE_JPEG_QUALITY, 85])
        t = cv2.resize(im[ARENA_Y[0]:ARENA_Y[1]], (472, 736))
        cv2.putText(t, name, (8, 26), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 255), 2)
        tiles.append(t)
    for k in range(0, len(tiles), 12):
        group = tiles[k:k + 12] + [np.zeros_like(tiles[0])] * (12 - len(tiles[k:k + 12]))
        sheet = np.vstack([np.hstack(group[r * 6:(r + 1) * 6]) for r in range(2)])
        cv2.imwrite(str(gate / f"sheet_{k // 12:02d}.jpg"), sheet, [cv2.IMWRITE_JPEG_QUALITY, 82])
    (gate / "flags.json").write_text(json.dumps(flags, indent=0))
    print(f"{sum(len(b) for b in labels.values())} boxes in {len(labels)} frames; {len(flags)} flags:")
    for f in flags:
        print("  ", f)

    # pre-label accuracy
    pre = defaultdict(list)
    for r in json.loads((RV / "prelabels.json").read_text()):
        pre[Path(r["name"]).stem].append((r["cls"], r["box"]))
    tp = cls_ok = n_pre = 0
    conf = Counter()
    for name, boxes in labels.items():
        used = set()
        for c, b in pre.get(name, []):
            n_pre += 1
            best = max(((iou(b, g), j) for j, (_, g) in enumerate(boxes) if j not in used), default=(0, None))
            if best[0] >= 0.5:
                used.add(best[1]); tp += 1
                gc = boxes[best[1]][0]
                cls_ok += gc == c
                if gc != c:
                    conf[(c, gc)] += 1
    n_gt = sum(len(b) for b in labels.values())
    print(f"\npre-labels vs corrected (IoU>=0.5): precision {tp / n_pre:.2f} ({tp}/{n_pre}), recall {tp / n_gt:.2f} "
          f"({tp}/{n_gt}), class accuracy of matched {cls_ok / max(1, tp):.2f}")
    print("most common pre-label -> true class errors:", conf.most_common(8))

    # sizes
    sizes = json.loads((ROOT / "sizes.json").read_text())
    print(f"\n{'class':24s} {'n':>4s} {'real med h':>10s} {'sizes.json':>10s} {'ratio':>6s}")
    for c in sorted(heights):
        s = sizes.get(c)
        print(f"{c:24s} {len(heights[c]):4d} {med_h[c]:10.0f} {s if s is None else round(s):>10} "
              f"{'' if not s else f'{med_h[c] / s:6.2f}'}")


if __name__ == "__main__":
    main()
