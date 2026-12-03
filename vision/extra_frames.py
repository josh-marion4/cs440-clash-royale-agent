"""Extra source frames for classes with few real cutouts (cut_real_units.py), taken between the keyframes.

    .venv/bin/python -I vision/extra_frames.py scan      -> frames/extra_scan.json  (YOLO on gameplay keyframes:
                                                    which keyframes show a thin class)
    .venv/bin/python -I vision/extra_frames.py extract   -> frames/extra/{A,B}/t<ms>.jpg

frames/{A,B}/k<i>.jpg is every 3rd HEVC keyframe (keyframes ~1 s apart, so k frames are ~3 s apart):
k<i> is at keyframe 3*(i-1). Around every keyframe showing a thin class, frames at -2, -1, +1, +2 s are
extracted (the gaps between k frames). Leak guard: no extra frame within 4 s of a real_val frame
(cut_real_units already skips real_val keyframes +-1, i.e. +-3 s).
"""
import argparse
import json
import re
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "vision"), str(ROOT / "tracking"), str(ROOT / "rl")]  # run from anywhere
from cut_real_units import YOLO_W, is_gameplay  # noqa: E402

THIN = ["snowman", "building_xbow", "building_mega_bomb", "golemite", "ice_spirits", "black_knight"]
VIDEOS = dict(zip("AB", sorted((ROOT / "footage").glob("*.MP4"))))
OFFSETS = (-2.0, -1.0, 1.0, 2.0)
VAL_GAP = 4.0
SCAN = ROOT / "frames/extra_scan.json"


def key_times(v):
    out = subprocess.run(["ffprobe", "-v", "error", "-select_streams", "v", "-show_entries", "packet=pts_time,flags",
                          "-of", "csv=p=0", str(VIDEOS[v])], capture_output=True, text=True, check=True).stdout
    kf = sorted(float(l.split(",")[0]) for l in out.splitlines() if "K" in l.split(",")[1])
    return kf[::3]  # k<i> = kf[3*(i-1)]


def scan(a):
    import cv2
    from ultralytics import YOLO
    yolo = YOLO(str(YOLO_W))
    bg = cv2.imread(str(ROOT / "arena_bg.png"))
    hits = {}
    for v in "AB":
        ps = sorted((ROOT / "frames" / v).glob("k*.jpg"))
        for i, p in enumerate(ps):
            if not is_gameplay(p, bg):
                continue
            r = yolo.predict(str(p), imgsz=1280, conf=0.35, device="mps", verbose=False)[0]
            cls = sorted({yolo.names[int(c)] for c in r.boxes.cls.cpu()} & set(THIN))
            if cls:
                hits[f"{v}_k{int(p.stem[1:]):04d}"] = cls
            if (i + 1) % 100 == 0:
                print(v, i + 1, len(ps), len(hits), flush=True)
    SCAN.write_text(json.dumps(hits, indent=0))
    per = {}
    for cs in hits.values():
        for c in cs:
            per[c] = per.get(c, 0) + 1
    print(len(hits), "keyframes with a thin class:", per)


def extract(a):
    hits = json.loads(SCAN.read_text())
    times = {v: key_times(v) for v in "AB"}
    val = {v: [] for v in "AB"}
    for p in (ROOT / "real_val/images").glob("*.jpg"):
        m = re.match(r"([AB])_k(\d+)", p.stem)
        if m:
            val[m.group(1)].append(times[m.group(1)][int(m.group(2)) - 1])
    want = {v: set() for v in "AB"}
    for key in hits:
        v, k = key[0], int(key[3:])
        for o in OFFSETS:
            t = round(times[v][k - 1] + o, 1)
            if t > 0 and all(abs(t - tv) >= VAL_GAP for tv in val[v]):
                want[v].add(t)
    for v in "AB":
        d = ROOT / "frames/extra" / v
        d.mkdir(parents=True, exist_ok=True)
        ts = sorted(want[v])
        print(v, len(ts), "frames", flush=True)
        for t in ts:
            f = d / f"t{int(round(t * 1000)):07d}.jpg"
            if not f.exists():  # accurate seek (decodes from the previous keyframe)
                subprocess.run(["ffmpeg", "-v", "error", "-ss", f"{t:.3f}", "-i", str(VIDEOS[v]), "-frames:v", "1",
                                "-q:v", "3", str(f)], check=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("cmd", choices=["scan", "extract"])
    a = p.parse_args()
    scan(a) if a.cmd == "scan" else extract(a)
