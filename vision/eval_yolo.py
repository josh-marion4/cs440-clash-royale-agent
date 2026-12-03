"""Offline YOLO evaluation on real_val with what-if variants (no retraining).

    .venv/bin/python -I vision/eval_yolo.py [--weights yolo_results/synth/weights/best.pt]

Predicts once (conf 0.001, cached in yolo_results/real_val_preds.json), then scores the SAME
predictions against several setups:
  raw                 as ultralytics val does (sanity: should be ~ the cloud number)
  arena filter        drop detections whose box centre is outside the arena (y 250-2080 px):
                      HUD, card hand and next-card art can't contain units
  GT = pre-labels     score against the uncorrected automatic pre-labels instead of the
                      hand-corrected labels -> how much label quality moves the measured number
  GT noise            corrected labels with simulated errors (missed boxes, wrong class, loose boxes)
"""
import argparse
import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
RV = ROOT / "real_val"
W, H = 1180, 2556
ARENA_Y = (250, 2080)
IOUS = np.linspace(0.5, 0.95, 10)


def names():
    return [l.strip() for l in (RV / "classes.txt").read_text().split("\n") if l.strip()]


def load_gt():
    gt = {}
    for f in sorted((RV / "labels").glob("*.txt")):
        if f.name == "labels.txt":
            continue
        b = []
        for line in f.read_text().split("\n"):
            p = line.split()
            if len(p) == 5:
                c, x, y, w, h = int(p[0]), *map(float, p[1:])
                b.append((c, (x - w / 2) * W, (y - h / 2) * H, (x + w / 2) * W, (y + h / 2) * H))
        gt[f.stem] = b
    return gt


def load_pre(nm):
    idx = {n: i for i, n in enumerate(nm)}
    pre = defaultdict(list)
    for r in json.loads((RV / "prelabels.json").read_text()):
        x, y, w, h = r["box"]
        if r["cls"] in idx:
            pre[Path(r["name"]).stem].append((idx[r["cls"]], x, y, x + w, y + h))
    return pre


def predict(weights, cache):
    if cache.exists():
        return json.loads(cache.read_text())
    from ultralytics import YOLO
    m = YOLO(weights)
    out = {}
    for img in sorted((RV / "images").glob("*.jpg")):
        r = m.predict(str(img), conf=0.001, iou=0.7, imgsz=1280, max_det=300, verbose=False, device="mps")[0]
        out[img.stem] = [(int(k), float(s), *map(float, b)) for b, k, s in
                         zip(r.boxes.xyxy.tolist(), r.boxes.cls.tolist(), r.boxes.conf.tolist())]
    cache.write_text(json.dumps(out))
    return out


def iou_mat(a, b):
    a, b = np.asarray(a, float).reshape(-1, 4), np.asarray(b, float).reshape(-1, 4)
    x0 = np.maximum(a[:, None, 0], b[None, :, 0]); y0 = np.maximum(a[:, None, 1], b[None, :, 1])
    x1 = np.minimum(a[:, None, 2], b[None, :, 2]); y1 = np.minimum(a[:, None, 3], b[None, :, 3])
    i = np.clip(x1 - x0, 0, None) * np.clip(y1 - y0, 0, None)
    aa = (a[:, 2] - a[:, 0]) * (a[:, 3] - a[:, 1]); ab = (b[:, 2] - b[:, 0]) * (b[:, 3] - b[:, 1])
    return i / (aa[:, None] + ab[None] - i + 1e-9)


def score(preds, gt, nc):
    """COCO-style matching per image (as ultralytics: same class, greedy by IoU), mAP50 / mAP50-95."""
    from ultralytics.utils.metrics import ap_per_class
    TP, CONF, PC, TC = [], [], [], []
    for name, g in gt.items():
        p = preds.get(name, [])
        TC += [c for c, *_ in g]
        if not p:
            continue
        pc = np.array([q[0] for q in p]); ps = np.array([q[1] for q in p])
        tp = np.zeros((len(p), len(IOUS)), bool)
        if g:
            gc = np.array([c for c, *_ in g])
            M = iou_mat([q[2:] for q in p], [b[1:] for b in g]) * (pc[:, None] == gc[None])
            for k, t in enumerate(IOUS):
                ii, jj = np.nonzero(M >= t)
                if len(ii):
                    m = np.stack([ii, jj, M[ii, jj]], 1)
                    m = m[m[:, 2].argsort()[::-1]]
                    m = m[np.unique(m[:, 1], return_index=True)[1]]
                    m = m[np.unique(m[:, 0], return_index=True)[1]]
                    tp[m[:, 0].astype(int), k] = True
        TP.append(tp); CONF.append(ps); PC.append(pc)
    r = ap_per_class(np.concatenate(TP), np.concatenate(CONF), np.concatenate(PC), np.array(TC))
    ap, cls = r[5], r[6]
    per = {int(c): (float(ap[i, 0]), float(ap[i].mean())) for i, c in enumerate(cls)}
    return float(ap[:, 0].mean()), float(ap.mean()), per


def arena_only(preds):
    return {n: [q for q in p if ARENA_Y[0] <= (q[3] + q[5]) / 2 <= ARENA_Y[1]] for n, p in preds.items()}


def noisy(gt, rng, drop=0.0, swap=0.0, jitter=0.0, nc=17):
    out = {}
    for n, g in gt.items():
        b = []
        for c, x0, y0, x1, y1 in g:
            if rng.random() < drop:
                continue
            if rng.random() < swap:
                c = int(rng.integers(nc))
            if jitter:
                w, h = x1 - x0, y1 - y0
                x0, x1 = x0 + rng.normal(0, jitter) * w, x1 + rng.normal(0, jitter) * w
                y0, y1 = y0 + rng.normal(0, jitter) * h, y1 + rng.normal(0, jitter) * h
            b.append((c, x0, y0, x1, y1))
        out[n] = b
    return out


def main():
    a = argparse.ArgumentParser()
    a.add_argument("--weights", default=str(ROOT / "yolo_results/synth/weights/best.pt"))
    a = a.parse_args()
    nm = names()
    preds = predict(a.weights, ROOT / "yolo_results/real_val_preds.json")
    gt = load_gt()
    rows = []

    def run(label, P, G):
        m50, m, per = score(P, G, len(nm))
        rows.append((label, m50, m, per))
        print(f"{label:44s} mAP50 {m50:.3f}  mAP50-95 {m:.3f}", flush=True)

    run("raw", preds, gt)
    fp_out = sum(1 for p in preds.values() for q in p if q[1] > 0.25 and not ARENA_Y[0] <= (q[3] + q[5]) / 2 <= ARENA_Y[1])
    fp_all = sum(1 for p in preds.values() for q in p if q[1] > 0.25)
    print(f"   detections conf>0.25 outside the arena: {fp_out} of {fp_all}")
    A = arena_only(preds)
    run("arena filter", A, gt)
    run("arena filter, GT = uncorrected pre-labels", A, {n: load_pre(nm).get(n, []) for n in gt})
    rng = np.random.default_rng(0)
    for lab, kw in [("GT noise: 10% boxes missing", dict(drop=0.1)),
                    ("GT noise: 25% boxes missing", dict(drop=0.25)),
                    ("GT noise: 10% wrong class", dict(swap=0.1)),
                    ("GT noise: 25% wrong class", dict(swap=0.25)),
                    ("GT noise: edges jittered 5% of size", dict(jitter=0.05)),
                    ("GT noise: edges jittered 15% of size", dict(jitter=0.15))]:
        run("arena filter, " + lab, A, noisy(gt, rng, nc=len(nm), **kw))

    print(f"\nper class mAP50: {'raw':>6s} {'arena':>6s}")
    for i, n in enumerate(nm):
        if i in rows[0][3]:
            print(f"  {n:24s} {rows[0][3][i][0]:6.3f} {rows[1][3].get(i, (0, 0))[0]:6.3f}")
    (ROOT / "yolo_results/eval_variants.json").write_text(json.dumps(
        [dict(label=l, mAP50=m50, mAP50_95=m, per_class={nm[k]: v for k, v in per.items()}) for l, m50, m, per in rows],
        indent=1))


if __name__ == "__main__":
    sys.exit(main())
