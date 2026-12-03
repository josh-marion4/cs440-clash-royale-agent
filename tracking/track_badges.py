"""Step 6 (interim, no YOLO needed): track units in the footage by their level badges.

    python -I tracking/track_badges.py run   [--fps 10] [--procs 8]          # detect + track, ~20 min
    python -I tracking/track_badges.py draw  [--video A] [--match 0]         # gate images

Every unit with a "15" badge (rv_common.find_badges, team from badge colour) is tracked
with frame-to-frame Hungarian matching (same team, distance gate, short coasting). Each
video is split into --procs chunks, decoded with ffmpeg at --fps, and tracks that cross
chunk boundaries are stitched afterwards. Matches are split at non-gameplay gaps.

Position = badge centre + (0, UNIT_DY) px, roughly the unit's body centre (the badge sits
above the unit). Tile coords via arena_map.px_to_tile. For each track a frame crop around
the badge at ~1 s age is saved (tracks/crops/) so its class can be fitted later (Fitter or YOLO).

Output tracks/<video>.json: {"fps", "matches": [[t0, t1], ...], "tracks": [
  {"id", "team", "match", "t": [...], "x": [...], "y": [...] (px), "col": [...], "row": [...],
   "crop": "crops/...jpg", "crop_badge": [bx, by] (badge top-left in the crop)}]}
Videos: footage/*.MP4 in sorted order are A and B (same as frames/A, frames/B).
"""
import argparse
import json
import subprocess
import sys
from multiprocessing import Pool
from pathlib import Path

import cv2
import numpy as np
from scipy.optimize import linear_sum_assignment

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "vision"), str(ROOT / "tracking"), str(ROOT / "rl")]  # run from anywhere
from arena_map import px_to_tile  # noqa: E402
from rv_common import find_badges_fast as find_badges, load_badges  # noqa: E402

W, H = 1180, 2556
BADGE_W, BADGE_H = 33, 37
UNIT_DY = 70            # badge centre -> body centre (px); class-dependent, refined later
GATE_PX = 45            # max jump per frame at 10 fps (fastest unit ~2 tiles/s = 12 px / 0.1 s)
COAST = 6               # frames a track may go unseen (card-name popups, overlaps)
MIN_LEN = 5             # drop tracks shorter than this (frames with a detection)
CROP_AGE = 10           # save the crop at this many detections (~1 s, after deploy)
OUT = ROOT / "tracks"


def videos():
    return dict(zip("AB", sorted((ROOT / "footage").glob("*.MP4"))))


def duration(f):
    return float(subprocess.check_output(["ffprobe", "-v", "error", "-show_entries", "format=duration",
                                          "-of", "csv=p=0", str(f)]))


def frames(f, t0, t1, fps):
    cmd = ["ffmpeg", "-v", "error", "-hwaccel", "videotoolbox", "-ss", f"{t0:.2f}", "-t", f"{t1 - t0:.2f}",
           "-i", str(f), "-vf", f"fps={fps}", "-f", "rawvideo", "-pix_fmt", "bgr24", "-"]
    p = subprocess.Popen(cmd, stdout=subprocess.PIPE)
    k, n = 0, W * H * 3
    while True:
        b = p.stdout.read(n)
        if len(b) < n:
            break
        yield t0 + k / fps, np.frombuffer(b, np.uint8).reshape(H, W, 3)
        k += 1
    p.wait()


class Tracker:
    def __init__(self):
        self.active, self.done, self.next_id = [], [], 0

    def update(self, t, dets, frame, crop_dir, tag):
        for team in ("red", "blue"):
            trs = [tr for tr in self.active if tr["team"] == team]
            ds = [d for d in dets if d[0] == team]
            if trs and ds:
                pred = np.array([[tr["x"][-1] + tr["vx"] * tr["miss1"], tr["y"][-1] + tr["vy"] * tr["miss1"]]
                                 for tr in trs])
                pos = np.array([[d[1], d[2]] for d in ds], float)
                C = np.linalg.norm(pred[:, None] - pos[None], axis=2)
                gate = np.array([GATE_PX * tr["miss1"] ** 0.5 for tr in trs])[:, None]
                C = np.where(C <= gate, C, 1e6)
                ri, ci = linear_sum_assignment(C)
                pairs = [(r, c) for r, c in zip(ri, ci) if C[r, c] < 1e6]
            else:
                pairs = []
            used_t, used_d = {r for r, _ in pairs}, {c for _, c in pairs}
            for r, c in pairs:
                tr, d = trs[r], ds[c]
                dx, dy = d[1] - tr["x"][-1], d[2] - tr["y"][-1]
                tr["vx"] = 0.5 * tr["vx"] + 0.5 * dx / tr["miss1"]
                tr["vy"] = 0.5 * tr["vy"] + 0.5 * dy / tr["miss1"]
                tr["t"].append(t); tr["x"].append(d[1]); tr["y"].append(d[2]); tr["miss1"] = 1
                if len(tr["t"]) == CROP_AGE:
                    self._crop(tr, frame, crop_dir, tag)
            for i, tr in enumerate(trs):
                if i not in used_t:
                    tr["miss1"] += 1
            for j, d in enumerate(ds):
                if j not in used_d:
                    self.active.append(dict(id=f"{tag}_{self.next_id}", team=team, t=[t], x=[d[1]], y=[d[2]],
                                            vx=0.0, vy=0.0, miss1=1))
                    self.next_id += 1
        still = []
        for tr in self.active:
            (self.done if tr["miss1"] > COAST else still).append(tr)
        self.active = still

    @staticmethod
    def _crop(tr, frame, crop_dir, tag):
        bx, by = int(tr["x"][-1] - BADGE_W / 2), int(tr["y"][-1] - BADGE_H / 2)
        x0, y0 = max(0, bx - 260), max(0, by - 40)
        x1, y1 = min(W, bx + 300), min(H, by + 480)
        name = f"{tr['id']}.jpg"
        cv2.imwrite(str(crop_dir / name), frame[y0:y1, x0:x1], [cv2.IMWRITE_JPEG_QUALITY, 90])
        tr["crop"], tr["crop_badge"], tr["crop_origin"] = f"crops/{name}", [bx - x0, by - y0], [x0, y0]

    def finish(self):
        self.done += self.active
        self.active = []
        return [tr for tr in self.done if len(tr["t"]) >= MIN_LEN]


def gameplay(frame, bg_small):
    small = cv2.resize(frame, (295, 639), interpolation=cv2.INTER_AREA).astype(np.int16)
    return float(np.median(np.abs(small - bg_small).max(2)[62:520])) < 40


def run_chunk(args):
    vid, f, t0, t1, fps, k = args
    cv2.setNumThreads(1)
    tpl = load_badges()
    bg_small = cv2.resize(cv2.imread(str(ROOT / "arena_bg.png")), (295, 639), interpolation=cv2.INTER_AREA).astype(np.int16)
    crop_dir = OUT / "crops"
    tr, play = Tracker(), []
    for t, fr in frames(f, t0, t1, fps):
        g = gameplay(fr, bg_small)
        play.append((round(t, 3), g))
        if not g:
            continue
        dets = [(team, x + BADGE_W / 2, y + BADGE_H / 2) for team, x, y, s in find_badges(fr, tpl)]
        tr.update(round(t, 3), dets, fr, crop_dir, f"{vid}{k}")
    tracks = tr.finish()
    for x in tracks:
        for key in ("vx", "vy", "miss1"):
            x.pop(key)
    print(f"{vid} chunk {k} {t0:.0f}-{t1:.0f}s: {len(tracks)} tracks", flush=True)
    return vid, k, play, tracks


def stitch(chunks, fps):
    """Join a track ending at a chunk's last frame to one starting at the next chunk's first frame."""
    out = []
    for k, (play, tracks) in enumerate(chunks):
        if out and play:
            t_first = play[0][0]
            ends = [x for x in out if abs(x["t"][-1] - prev_last) < 1e-6]
            for x in [x for x in tracks if abs(x["t"][0] - t_first) < 1e-6]:
                c = [e for e in ends if e["team"] == x["team"] and
                     np.hypot(e["x"][-1] - x["x"][0], e["y"][-1] - x["y"][0]) < GATE_PX]
                if c:
                    e = min(c, key=lambda e: np.hypot(e["x"][-1] - x["x"][0], e["y"][-1] - x["y"][0]))
                    for key in ("t", "x", "y"):
                        e[key] += x[key]
                    if "crop" not in e and "crop" in x:
                        e.update(crop=x["crop"], crop_badge=x["crop_badge"], crop_origin=x["crop_origin"])
                    ends.remove(e)
                    tracks = [y for y in tracks if y is not x]
        out += tracks
        if play:
            prev_last = play[-1][0]
    return out


def matches_from(play, fps, min_gap=8.0, min_len=60.0):
    """Gameplay intervals: runs of gameplay frames, joined across gaps shorter than min_gap s."""
    runs, cur = [], None
    for t, g in play:
        if g:
            if cur and t - cur[1] <= min_gap:
                cur[1] = t
            else:
                if cur:
                    runs.append(cur)
                cur = [t, t]
    if cur:
        runs.append(cur)
    return [r for r in runs if r[1] - r[0] >= min_len]


def cmd_run(a):
    (OUT / "crops").mkdir(parents=True, exist_ok=True)
    jobs = []
    for vid, f in videos().items():
        if a.video and vid != a.video:
            continue
        dur = duration(f) if a.end is None else a.end
        edges = np.linspace(a.start, dur, a.procs + 1)
        jobs += [(vid, f, float(edges[k]), float(edges[k + 1]), a.fps, k) for k in range(a.procs)]
    with Pool(a.procs) as pool:
        res = pool.map(run_chunk, jobs, chunksize=1)
    for vid in sorted({r[0] for r in res}):
        rs = sorted([r for r in res if r[0] == vid], key=lambda r: r[1])
        play = [p for r in rs for p in r[2]]
        tracks = stitch([(r[2], r[3]) for r in rs], a.fps)
        ms = matches_from(play, a.fps)
        for x in tracks:
            x["match"] = next((i for i, (m0, m1) in enumerate(ms) if m0 - 1 <= x["t"][0] <= m1 + 1), -1)
            c, r = px_to_tile(np.array(x["x"]), np.array(x["y"]) + UNIT_DY)
            x["col"] = np.round(c, 2).tolist(); x["row"] = np.round(r, 2).tolist()
            x["x"] = [round(v, 1) for v in x["x"]]; x["y"] = [round(v, 1) for v in x["y"]]
        tracks.sort(key=lambda x: x["t"][0])
        (OUT / f"{vid}.json").write_text(json.dumps(dict(fps=a.fps, unit_dy=UNIT_DY, matches=ms, tracks=tracks)))
        print(f"{vid}: {len(ms)} matches {[(round(m0), round(m1)) for m0, m1 in ms]}, {len(tracks)} tracks")


def cmd_draw(a):
    d = json.loads((OUT / f"{a.video}.json").read_text())
    bg = cv2.imread(str(ROOT / "arena_bg.png"))
    m0, m1 = d["matches"][a.match]
    trs = [x for x in d["tracks"] if x["match"] == a.match and len(x["t"]) >= 10]
    im = (bg * 0.6).astype(np.uint8)
    for x in trs:
        col = (60, 60, 255) if x["team"] == "red" else (255, 160, 40)
        pts = np.array([x["x"], np.array(x["y"]) + d["unit_dy"]], np.int32).T.reshape(-1, 1, 2)
        cv2.polylines(im, [pts], False, col, 2, cv2.LINE_AA)
        cv2.circle(im, tuple(pts[0, 0]), 6, (255, 255, 255), -1)
    cv2.putText(im, f"{a.video} match {a.match} ({m0:.0f}-{m1:.0f}s): {len(trs)} tracks >= 1 s; dot = start",
                (20, 230), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (255, 255, 255), 2)
    out = OUT / f"{a.video}_m{a.match}_traj.jpg"
    cv2.imwrite(str(out), im[200:2100], [cv2.IMWRITE_JPEG_QUALITY, 88])
    print(out)
    # check frames: tracks drawn with ids + their last 3 s on real frames
    f = videos()[a.video]
    ts = np.linspace(m0 + 20, m1 - 10, a.check)
    tiles = []
    for t_check in ts:
        fr = next(frames(f, t_check, t_check + 0.2, 10))[1].copy()
        for x in d["tracks"]:
            tt = np.array(x["t"])
            sel = (tt <= t_check + 0.05) & (tt >= t_check - 3)
            if not sel.any() or tt[-1] < t_check - 0.05 or tt[0] > t_check + 0.05:
                continue
            col = (60, 60, 255) if x["team"] == "red" else (255, 160, 40)
            pts = np.array([np.array(x["x"])[sel], np.array(x["y"])[sel] + d["unit_dy"]], np.int32).T.reshape(-1, 1, 2)
            cv2.polylines(fr, [pts], False, col, 4, cv2.LINE_AA)
            cv2.circle(fr, tuple(pts[-1, 0]), 9, col, -1)
            cv2.putText(fr, x["id"].split("_")[1], tuple(pts[-1, 0] + [12, 0]), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (255, 255, 255), 3)
        cv2.putText(fr, f"t={t_check:.1f}s", (20, 300), cv2.FONT_HERSHEY_SIMPLEX, 1.5, (255, 255, 255), 4)
        tiles.append(cv2.resize(fr[250:2090], (590, 920)))
    out = OUT / f"{a.video}_m{a.match}_check.jpg"
    cv2.imwrite(str(out), np.hstack(tiles), [cv2.IMWRITE_JPEG_QUALITY, 85])
    print(out)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("cmd", choices=["run", "draw"])
    p.add_argument("--fps", type=int, default=10)
    p.add_argument("--procs", type=int, default=8)
    p.add_argument("--video", default="")
    p.add_argument("--start", type=float, default=0.0)
    p.add_argument("--end", type=float, default=None)
    p.add_argument("--match", type=int, default=0)
    p.add_argument("--check", type=int, default=4)
    a = p.parse_args()
    if a.cmd == "run":
        cmd_run(a)
    else:
        a.video = a.video or "A"
        cmd_draw(a)


if __name__ == "__main__":
    main()
