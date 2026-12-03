"""Build a clean arena background from gameplay footage.

Takes the per-pixel median of frames sampled across a match. Troops move, so
they vanish from the median; the arena, towers and UI (which stay put) remain.

Usage:
    python vision/clean_background.py match.mp4 arena_bg.png [--frames 60] [--start 3] [--end -5]
    --start/--end are seconds; a negative end counts back from the end of the video.
"""
import argparse

import cv2
import numpy as np

p = argparse.ArgumentParser()
p.add_argument("video")
p.add_argument("out")
p.add_argument("--frames", type=int, default=60)
p.add_argument("--start", type=float, default=3.0, help="skip intro/loading seconds")
p.add_argument("--end", type=float, default=-5.0, help="skip end-screen seconds")
a = p.parse_args()

cap = cv2.VideoCapture(a.video)
fps = cap.get(cv2.CAP_PROP_FPS) or 30
n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
dur = n / fps
t0, t1 = a.start, (dur + a.end if a.end < 0 else a.end)
frames = []
for t in np.linspace(t0, t1, a.frames):
    cap.set(cv2.CAP_PROP_POS_FRAMES, int(t * fps))
    ok, f = cap.read()
    if ok:
        frames.append(f)
if not frames:
    raise SystemExit("no frames read; check the video path and --start/--end")
bg = np.median(np.stack(frames), axis=0).astype(np.uint8)
cv2.imwrite(a.out, bg)
print(f"{len(frames)} frames from {t0:.0f}s-{t1:.0f}s of {dur:.0f}s video -> {a.out} ({bg.shape[1]}x{bg.shape[0]})")
