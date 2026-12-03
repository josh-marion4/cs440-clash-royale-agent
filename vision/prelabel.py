"""Pre-label real validation frames (step 3) for a human to correct.

For every level badge found by pick_val_frames.py, fits each class that badge's
team plays (rv_common.TEAM_CLASSES) at its calibrated size and keeps the best.
Units without a badge (Witch skeletons, often Ice Spirits / Elixir Blobs) are
NOT found: the human pass adds them.

Usage:
    python vision/prelabel.py [--val real_val] [--limit N]
Output (real_val/):
    labels/<frame>.txt   YOLO boxes (class ids = order in classes.txt)
    classes.txt          class names, one per line (same order as generate_synth)
    prelabels.json       per box: class, team, score, runner-up, margin
    review/<frame>.jpg   overlays (yellow = low margin, check first)
"""
import sys
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "vision"), str(ROOT / "tracking"), str(ROOT / "rl")]  # run from anywhere
import argparse
import json
from multiprocessing import Pool
from pathlib import Path

import cv2

from rv_common import TEAM_CLASSES, Fitter

FIT = None


def work(job):
    global FIT
    cv2.setNumThreads(1)
    if FIT is None:
        FIT = Fitter()
    name, path, team, bx, by = job
    fr = cv2.imread(path)
    res = FIT.fit(fr, bx, by, TEAM_CLASSES[team], team == "red")
    if not res:
        return None
    (v, cls, box) = res[0]
    runner = res[1] if len(res) > 1 else (0, None, None)
    margin = (v - runner[0]) / max(abs(v), 1.0)
    return dict(name=name, team=team, badge=[bx, by], cls=cls, box=box, score=round(v),
                runner=runner[1], margin=round(margin, 3))


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--val", default="real_val")
    p.add_argument("--limit", type=int, default=0, help="only the first N frames (for timing)")
    p.add_argument("--low", type=float, default=0.15, help="margin below this = flagged for review")
    p.add_argument("--nms", type=float, default=0.6, help="drop a box overlapping a higher-scoring one by this IoU")
    p.add_argument("--from-json", action="store_true", help="skip fitting, redo NMS/labels/overlays from prelabels.json")
    a = p.parse_args()
    val = Path(a.val)
    classes = sorted(d.name for d in Path("bodies").iterdir() if d.is_dir() and d.name != "audit")
    (val / "classes.txt").write_text("\n".join(classes) + "\n")
    frames = json.loads((val / "frames.json").read_text())
    if a.limit:
        frames = frames[:a.limit]
    jobs = [(r["name"], str(val / "images" / r["name"]), t, x, y) for r in frames for t, x, y, _ in r["badges"]]
    if a.from_json:
        out = json.loads((val / "prelabels_raw.json").read_text() if (val / "prelabels_raw.json").exists()
                         else (val / "prelabels.json").read_text())
    else:
        with Pool(8) as pool:
            out = [o for o in pool.imap(work, jobs, chunksize=1) if o]
    (val / "prelabels_raw.json").write_text(json.dumps(out, indent=1))
    (val / "labels").mkdir(exist_ok=True)
    (val / "review").mkdir(exist_ok=True)
    by = {}
    for o in out:
        by.setdefault(o["name"], []).append(o)
    # nearby badges often lock onto the same big unit: drop boxes that mostly overlap a better one
    def iou(a, b):
        ax, ay, aw, ah = a; bx, by_, bw, bh = b
        ix = max(0, min(ax + aw, bx + bw) - max(ax, bx)); iy = max(0, min(ay + ah, by_ + bh) - max(ay, by_))
        i = ix * iy
        return i / (aw * ah + bw * bh - i + 1e-6)
    n_dup = 0
    for name, boxes in by.items():
        keep = []
        for o in sorted(boxes, key=lambda o: -o["score"]):
            if all(iou(o["box"], k["box"]) < a.nms for k in keep):
                keep.append(o)
            else:
                n_dup += 1
        by[name] = keep
    out = [o for boxes in by.values() for o in boxes]
    (val / "prelabels.json").write_text(json.dumps(out, indent=1))
    for r in frames:
        im = cv2.imread(str(val / "images" / r["name"]))
        H, W = im.shape[:2]
        lines = []
        for o in by.get(r["name"], []):
            x, y, w, h = o["box"]
            lines.append(f"{classes.index(o['cls'])} {(x + w / 2) / W:.6f} {(y + h / 2) / H:.6f} {w / W:.6f} {h / H:.6f}")
            col = (0, 230, 255) if o["margin"] < a.low else ((80, 80, 255) if o["team"] == "red" else (255, 160, 60))
            cv2.rectangle(im, (x, y), (x + w, y + h), col, 3)
            cv2.putText(im, f"{o['cls']} {o['margin']:.2f}", (x, y + h + 24), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 0), 4)
            cv2.putText(im, f"{o['cls']} {o['margin']:.2f}", (x, y + h + 24), cv2.FONT_HERSHEY_SIMPLEX, 0.8, col, 2)
        (val / "labels" / (Path(r["name"]).stem + ".txt")).write_text("\n".join(lines) + ("\n" if lines else ""))
        cv2.imwrite(str(val / "review" / r["name"]), cv2.resize(im, None, fx=0.5, fy=0.5), [cv2.IMWRITE_JPEG_QUALITY, 85])
    low = sum(o["margin"] < a.low for o in out)
    print(f"{len(frames)} frames, {len(jobs)} badges -> {len(out)} boxes ({n_dup} duplicates dropped), "
          f"{low} flagged (margin < {a.low})")


if __name__ == "__main__":
    main()
