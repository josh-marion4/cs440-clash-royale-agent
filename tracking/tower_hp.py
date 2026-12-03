"""Read tower HP from the HP bars in footage (for the step-7 replay gate).

    python -I tracking/tower_hp.py check                 # read the real_val frames -> tracks/tower_check.jpg
    python -I tracking/tower_hp.py run [--fps 2]         # both videos -> tracks/towers_<A|B>.json

Bar geometry (1180x2556 frames, normal battle view; measured on footage):
  enemy princess bars rows 466-472, x 200-340 (left) / 886-1026 (right), red fill
  our princess bars   rows 1561-1573, same x, blue fill
  our king bar        rows 1929-1937, x 522-714, blue
  enemy king bar      rows 236-252, x 522-714, red; only shown once the king is damaged/active
Fill fraction = HP / max HP (checked against the on-screen numbers to ~2%).
A bar that is not found reads None (destroyed, hidden, or - enemy king - not shown yet = full).
`view` is False for the zoomed-out replay / end screen (no card hand; arena drawn smaller),
where the bar positions and arena_map do not apply.
"""
import argparse
import json
import sys
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "vision"), str(ROOT / "tracking"), str(ROOT / "rl")]  # run from anywhere

BARS = {  # name: (x0, x1, y0, y1, red?)
    "enemy_left": (200, 340, 466, 473, True),
    "enemy_right": (886, 1026, 466, 473, True),
    "enemy_king": (522, 714, 236, 253, True),
    "our_left": (200, 340, 1561, 1574, False),
    "our_right": (886, 1026, 1561, 1574, False),
    "our_king": (522, 714, 1929, 1938, False),
}


def battle_view(frame):
    """Normal battle view has the dark card-hand panel at the bottom; the zoomed-out replay /
    end screen shows green scenery there."""
    reg = frame[2150:2500:8, 200:1100:8].astype(np.int16)
    green = (reg[..., 1] > reg[..., 0] + 25) & (reg[..., 1] > reg[..., 2] + 25)
    return float(green.mean()) < 0.3


def read_bar(hsv, x0, x1, y0, y1, red):
    reg = hsv[y0:y1, x0:x1]
    h, s, v = reg[..., 0].astype(int), reg[..., 1], reg[..., 2]
    hue = ((h > 160) | (h < 6)) if red else ((h > 90) & (h < 108))
    fill = hue & (s > 90) & (v > 185)
    empty = (v < 140) & (s > 60)
    # pick the best row band (enemy king bar sits a few px differently between frames)
    if fill.shape[0] > 8:
        k = int(np.argmax([fill[i:i + 5].mean() + empty[i:i + 5].mean() for i in range(fill.shape[0] - 4)]))
        fill, empty = fill[k:k + 5], empty[k:k + 5]
    fc, ec = fill.mean(0) > 0.5, empty.mean(0) > 0.5
    if (fc | ec).mean() < 0.75 or fc[:6].mean() < 0.5 and ec[:6].mean() < 0.5:
        return None
    # last column of the fill run (allow small gaps from digits / sparks)
    last, gap = -1, 0
    for i, f in enumerate(fc):
        if f:
            last, gap = i, 0
        else:
            gap += 1
            if gap > 8:
                break
    return round((last + 1) / len(fc), 3)


def read_frame(frame):
    if not battle_view(frame):
        return {"view": False}
    hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
    return {"view": True, **{k: read_bar(hsv, *b) for k, b in BARS.items()}}


def cmd_check(a):
    names = a.frames.split(",")
    files = [ROOT / "real_val" / "images" / f"{n}.jpg" for n in names]
    tiles = []
    for f in files:
        im = cv2.imread(str(f))
        r = read_frame(im)
        for k, (x0, x1, y0, y1, red) in BARS.items():
            cv2.rectangle(im, (x0, y0), (x1, y1), (0, 255, 255), 1)
            val = r.get(k)
            txt = "-" if val is None else f"{val:.2f}"
            if r["view"]:
                cv2.putText(im, txt, (x0, y1 + 34), cv2.FONT_HERSHEY_SIMPLEX, 1.1, (0, 0, 0), 6)
                cv2.putText(im, txt, (x0, y1 + 34), cv2.FONT_HERSHEY_SIMPLEX, 1.1, (0, 255, 255), 2)
        cv2.putText(im, f.stem + ("" if r["view"] else " NOT battle view"), (20, 140), cv2.FONT_HERSHEY_SIMPLEX, 1.4, (0, 255, 255), 3)
        tiles.append(cv2.resize(im[100:2100], (472, 800)))
    out = ROOT / "tracks" / "tower_check.jpg"
    out.parent.mkdir(exist_ok=True)
    cv2.imwrite(str(out), np.vstack([np.hstack(tiles[:4]), np.hstack(tiles[4:8])]))
    print(out)


def run_chunk(args):
    from track_badges import frames
    f, t0, t1, fps = args
    cv2.setNumThreads(1)
    return [dict(t=round(t, 2), **read_frame(fr)) for t, fr in frames(f, t0, t1, fps)]


def cmd_run(a):
    from multiprocessing import Pool
    from track_badges import duration, videos
    for vid, f in videos().items():
        dur = duration(f)
        e = np.linspace(0, dur, a.procs + 1)
        with Pool(a.procs) as pool:
            rs = pool.map(run_chunk, [(f, float(e[k]), float(e[k + 1]), a.fps) for k in range(a.procs)])
        out = [r for c in rs for r in c]
        (ROOT / "tracks" / f"towers_{vid}.json").write_text(json.dumps(out))
        print(vid, len(out), "frames;", sum(not r["view"] for r in out), "not battle view", flush=True)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("cmd", choices=["check", "run"])
    p.add_argument("--fps", type=float, default=2)
    p.add_argument("--procs", type=int, default=4)
    p.add_argument("--frames", default="A_k0011,A_k0124,B_k0580,B_k0324,A_k0452,B_k0013,A_k0202,B_k0091")
    a = p.parse_args()
    {"check": cmd_check, "run": cmd_run}[a.cmd](a)


if __name__ == "__main__":
    main()
