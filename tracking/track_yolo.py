"""Track every detected unit in the footage with the YOLO detector + ByteTrack (for fitting movement, 2026-12-02).

    .venv/bin/python -I tracking/track_yolo.py run [--fps 5] [--procs 2]    -> tracks/yolo_<A|B>.json
    .venv/bin/python -I tracking/track_yolo.py draw [--video A --match 0]   -> tracks/yolo_<A>_m<k>.jpg

One tracking pass per match (match intervals from tracks/<A|B>.json, found by track_badges.py), so no stitching.
Frames decoded with track_badges.frames() (ffmpeg, videotoolbox); zoomed-out replay frames are skipped
(track_badges.gameplay). Team comes from the class (every class belongs to one deck: rv_common.TEAM_CLASSES).

Output: {"fps", "weights", "tracks": [{"id", "match", "cls", "team", "conf", "t": [...], "cx", "cy" (box centre px),
"h" (box height px), "col", "row" (tiles of the box centre, arena_map.px_to_tile)}]}
"""
import argparse
import json
import sys
from collections import Counter
from multiprocessing import get_context
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "vision"), str(ROOT / "tracking"), str(ROOT / "rl")]  # run from anywhere
from arena_map import px_to_tile  # noqa: E402
from rv_common import TEAM_CLASSES  # noqa: E402
import platform  # noqa: E402
import subprocess  # noqa: E402

from track_badges import H, W, gameplay, videos  # noqa: E402


def frames(f, t0, t1, fps):
    """Decode [t0, t1) at fps as BGR frames (track_badges.frames without the Mac-only videotoolbox flag)."""
    hw = ["-hwaccel", "videotoolbox"] if platform.system() == "Darwin" else []
    cmd = ["ffmpeg", "-v", "error", *hw, "-ss", f"{t0:.2f}", "-t", f"{t1 - t0:.2f}", "-i", str(f),
           "-vf", f"fps={fps}", "-f", "rawvideo", "-pix_fmt", "bgr24", "-"]
    p = subprocess.Popen(cmd, stdout=subprocess.PIPE)
    k, n = 0, W * H * 3
    while True:
        b = p.stdout.read(n)
        if len(b) < n:
            break
        yield t0 + k / fps, np.frombuffer(b, np.uint8).reshape(H, W, 3)
        k += 1
    p.wait()

WEIGHTS = ROOT / "yolo_results/synth/weights/best.pt"
CLASS_TEAM = {c: t for t, cs in TEAM_CLASSES.items() for c in cs}
SKIP = {"elixir_drop"}
MIN_LEN = 4  # detections


def run_match(args):
    vid, f, k, t0, t1, fps, device = args
    from ultralytics import YOLO
    cv2.setNumThreads(1)
    model = YOLO(str(WEIGHTS))
    bg_small = cv2.resize(cv2.imread(str(ROOT / "arena_bg.png")), (295, 639), interpolation=cv2.INTER_AREA).astype(np.int16)
    tr = {}
    n = 0
    for t, fr in frames(f, t0, t1, fps):
        if not gameplay(fr, bg_small):
            continue
        r = model.track(fr, persist=True, tracker="bytetrack.yaml", imgsz=1280, conf=0.3, device=device, verbose=False)[0]
        n += 1
        if r.boxes.id is None:
            continue
        for (x0, y0, x1, y1), c, s, i in zip(r.boxes.xyxy.tolist(), r.boxes.cls.tolist(), r.boxes.conf.tolist(),
                                              r.boxes.id.tolist()):
            name = r.names[int(c)]
            if name in SKIP:
                continue
            d = tr.setdefault(int(i), dict(cls=[], conf=[], t=[], cx=[], cy=[], h=[]))
            d["cls"].append(name); d["conf"].append(s); d["t"].append(round(t, 2))
            d["cx"].append(round((x0 + x1) / 2, 1)); d["cy"].append(round((y0 + y1) / 2, 1)); d["h"].append(round(y1 - y0, 1))
    out = []
    for i, d in tr.items():
        if len(d["t"]) < MIN_LEN:
            continue
        cls = Counter(d["cls"]).most_common(1)[0][0]
        col, row = px_to_tile(np.array(d["cx"]), np.array(d["cy"]))
        out.append(dict(id=f"{vid}{k}_{i}", match=k, cls=cls, team=CLASS_TEAM.get(cls), conf=round(float(np.mean(d["conf"])), 3),
                        t=d["t"], cx=d["cx"], cy=d["cy"], h=d["h"], col=np.round(col, 2).tolist(), row=np.round(row, 2).tolist()))
    print(f"{vid} match {k} ({t0:.0f}-{t1:.0f}s): {n} frames, {len(out)} tracks", flush=True)
    return vid, out


def cmd_run(a):
    jobs = []
    for vid, f in videos().items():
        if a.only and vid not in a.only:
            continue
        ms = json.loads((ROOT / "tracks" / f"{vid}.json").read_text())["matches"]
        jobs += [(vid, f, k, float(m0), float(m1) + 0.5, a.fps, a.device) for k, (m0, m1) in enumerate(ms)]
    jobs.sort(key=lambda j: j[4] - j[3])  # shortest first; each finished match is saved right away
    if a.max_matches:
        jobs = jobs[:a.max_matches]
    acc = {}
    for v in {j[0] for j in jobs}:  # keep tracks already saved for this video only if re-running another video
        pass
    with get_context("spawn").Pool(a.procs) as pool:
        for vid, out in pool.imap_unordered(run_match, jobs):
            acc.setdefault(vid, []).extend(out)
            for v, tracks in acc.items():
                tracks = sorted(tracks, key=lambda x: (x["match"], x["t"][0]))
                (ROOT / "tracks" / f"yolo_{v}.json").write_text(json.dumps(dict(fps=a.fps, weights=str(WEIGHTS.relative_to(ROOT)),
                                                                              tracks=tracks)))
    for v, tracks in acc.items():
        print(v, len(tracks), "tracks", dict(Counter(t["cls"] for t in tracks).most_common()))


def cmd_draw(a):
    d = json.loads((ROOT / "tracks" / f"yolo_{a.video}.json").read_text())
    im = cv2.imread(str(ROOT / "arena_bg.png"))
    cols = {"red": (60, 60, 230), "blue": (230, 140, 40)}
    for t in d["tracks"]:
        if t["match"] != a.match or len(t["t"]) < 10:
            continue
        pts = np.array([t["cx"], t["cy"]], np.int32).T
        cv2.polylines(im, [pts], False, cols.get(t["team"], (200, 200, 200)), 2)
        cv2.circle(im, tuple(pts[0]), 6, (255, 255, 255), -1)
    out = ROOT / "tracks" / f"yolo_{a.video}_m{a.match}.jpg"
    cv2.imwrite(str(out), cv2.resize(im, (590, 1278)))
    print(out)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("cmd", choices=["run", "draw"])
    p.add_argument("--fps", type=float, default=5)
    p.add_argument("--procs", type=int, default=2)
    p.add_argument("--max-matches", type=int, default=0)
    p.add_argument("--only", default="", help="videos to process, e.g. A")
    p.add_argument("--device", default="cuda", help="cuda on the cloud pod; never run this on the 8 GB Mac")
    p.add_argument("--video", default="A")
    p.add_argument("--match", type=int, default=0)
    a = p.parse_args()
    {"run": cmd_run, "draw": cmd_draw}[a.cmd](a)
