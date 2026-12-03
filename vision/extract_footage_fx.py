"""Cut effect animations out of real footage by background difference -> RGBA frame sequences.

Effects that have no clean sprite in the APK atlases (the Zap scorch mark, the assembled troop
death cloud) are cut from clips where they happen over plain arena: with B = arena_bg.png and F
the frame, model F = a*E + (1-a)*B and take
    a = clip((max_channel |F - B| - NOISE) / FULL, 0, 1)      (soft alpha from the difference)
    E = B + (F - B) / a                                       (so compositing E over B gives F back)
Each effect is a short sequence (60 fps clip, every STEP-th frame) cropped to a fixed window, so
its size is battle scale (1180-wide frame) and the generator can play a random frame of it.

    .venv/bin/python -I vision/extract_footage_fx.py      -> effects/footage/<name>/fNNN.png + preview_<name>.jpg

Clips (footage/, user-supplied): zap2.mov = Zap on empty grass (left) + a troop death (right).
"""
import json
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
NOISE, FULL = 14.0, 90.0
STEP = 3

# name: clip, first/last frame (1-based, inclusive), crop window x0, y0, x1, y1 (frame px), exclude boxes
FX = {
    # exclude: (x0, y0, x1, y1[, last_frame]) boxes of non-effect pixels (UI popups, units' badges)
    "zap_impact": dict(clip="zap2.mov", frames=(4, 79), box=(270, 1170, 710, 1630),
                       exclude=[(466, 1270, 534, 1344, 12)]),  # "-2" elixir-spent popup (UI), visible f4-f12
    "death_cloud": dict(clip="zap2.mov", frames=(1, 79), box=(760, 700, 1120, 1070),
                        exclude=[(760, 1028, 1120, 1070)]),  # Night Witch badge/HP bar walking in below
}


def frames(clip, a, b):
    cap = cv2.VideoCapture(str(ROOT / "footage" / clip))
    i = 0
    while True:
        ok, fr = cap.read()
        if not ok:
            break
        i += 1
        if a <= i <= b and (i - a) % STEP == 0:
            yield i, fr
    cap.release()


def cut(F, B):
    F, B = F.astype(np.float32), B.astype(np.float32)
    d = F - B
    a = np.clip((np.abs(d).max(2) - NOISE) / FULL, 0, 1)
    a = cv2.GaussianBlur(a, (0, 0), 1.2)
    E = np.clip(B + d / np.maximum(a, 0.05)[..., None], 0, 255)
    return np.dstack([E, a * 255]).astype(np.uint8)


def over(rgba, bg):
    a = rgba[..., 3:4].astype(np.float32) / 255
    return (rgba[..., :3] * a + bg * (1 - a)).astype(np.uint8)


def main():
    bg = cv2.imread(str(ROOT / "arena_bg.png"))
    out = ROOT / "effects/footage"
    meta = {}
    for name, c in FX.items():
        x0, y0, x1, y1 = c["box"]
        d = out / name
        d.mkdir(parents=True, exist_ok=True)
        for f in d.glob("*.png"):
            f.unlink()
        tiles = []
        for i, fr in frames(c["clip"], *c["frames"]):
            F, B = fr[y0:y1, x0:x1], bg[y0:y1, x0:x1]
            rgba = cut(F, B)
            for ex in c["exclude"]:  # pixels of UI / units, not effect (feathered edge)
                ex0, ey0, ex1, ey1 = ex[:4]
                if len(ex) > 4 and i > ex[4]:
                    continue
                m = np.zeros(rgba.shape[:2], np.float32)
                m[max(0, ey0 - y0):max(0, ey1 - y0), max(0, ex0 - x0):max(0, ex1 - x0)] = 1
                m = np.maximum(m, cv2.GaussianBlur(m, (0, 0), 6))
                rgba[..., 3] = (rgba[..., 3] * (1 - m)).astype(np.uint8)
            cv2.imwrite(str(d / f"f{i:03d}.png"), rgba)
            # preview: original | cut on checker | cut over a different arena spot (top-left grass)
            h, w = F.shape[:2]
            chk = np.where(((np.mgrid[:h, :w].sum(0) // 16) % 2)[..., None] == 0, 210, 150).astype(np.uint8).repeat(3, 2)
            other = bg[1500:1500 + h, 600:600 + w] if 1500 + h <= bg.shape[0] and 600 + w <= bg.shape[1] else bg[:h, :w]
            t = np.hstack([F, over(rgba, chk), over(rgba, other)])
            t = cv2.resize(t, (t.shape[1] * 220 // h, 220))
            cv2.putText(t, f"f{i}", (6, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
            tiles.append(t)
        cols = 3
        tiles += [np.zeros_like(tiles[0])] * ((-len(tiles)) % cols)
        sheet = np.vstack([np.hstack(tiles[r:r + cols]) for r in range(0, len(tiles), cols)])
        cv2.imwrite(str(out / f"preview_{name}.jpg"), sheet, [cv2.IMWRITE_JPEG_QUALITY, 85])
        meta[name] = dict(c, n=len(tiles), step=STEP, fps=60)
        print(f"{name}: {len(list(d.glob('*.png')))} frames -> {d}")
    (out / "index.json").write_text(json.dumps(meta, indent=1))


if __name__ == "__main__":
    main()
