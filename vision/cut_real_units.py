"""Cut real unit sprites out of the footage with SAM, so synthetic frames use units exactly as the
game renders them (orientation, size, colours, team tint, lighting).

    .venv/bin/python -I vision/cut_real_units.py run   [--limit N]     -> real_cutouts/<class>/*.png + index.json
    .venv/bin/python -I vision/cut_real_units.py run --src extra --only a,b --append   (frames from extra_frames.py)
    .venv/bin/python -I vision/cut_real_units.py sheets                -> real_cutouts/review/<class>.jpg

1. Boxes: current YOLO (yolo_results_atlas/synth/weights/best.pt) on footage keyframes frames/{A,B}/k*.jpg.
   Frames in real_val (and their neighbouring keyframes) are skipped so the real-val metric stays honest.
2. Keep only clean boxes: confident, sized like the class (sizes.json +-35%), little overlap with any other box.
3. SAM 2.1 (models/sam2.1_b.pt) with the box as prompt -> mask; largest component, holes filled,
   badge + HP bar pixels removed (found with rv_common.find_badges_fast, which also gives the team).
4. Masks that look wrong (too empty / too full of the box / leaking along the box edge) are rejected.
"""
import argparse
import json
import re
import sys
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "vision"), str(ROOT / "tracking"), str(ROOT / "rl")]  # run from anywhere
from rv_common import TEAM_CLASSES, find_badges_fast, load_badges  # noqa: E402

CLASS_TEAM = {c: t for t, cs in TEAM_CLASSES.items() for c in cs}  # every class belongs to one deck
BUILDINGS = {"building_inferno_tower", "building_xbow"}
# HP bar colours (BGR, from generate_synth: fill, low-HP fill, empty part, outline; both teams)
BAR_COLS = np.array([(250, 207, 137), (98, 59, 208), (250, 240, 200), (175, 128, 237), (110, 79, 68),
                     (72, 51, 88), (60, 40, 8), (31, 17, 103), (175, 145, 96), (69, 41, 146)], np.int16)

OUT = ROOT / "real_cutouts"
YOLO_W = ROOT / "yolo_results_atlas/synth/weights/best.pt"
SAM_W = ROOT / "models/sam2.1_b.pt"
CONF = 0.55
CONF_RARE = 0.35  # classes the detector is weak on (few cutouts otherwise)
RARE = {"bats", "ice_spirits", "elixir_blob", "golemite", "building_mega_bomb", "electro_wizard", "dark_witch"}
MAX_OVERLAP = 0.12  # share of a box covered by other boxes
ARENA_Y = (250, 2080)


def val_exclusions():
    ex = set()
    for p in (ROOT / "real_val/images").glob("*.jpg"):
        m = re.match(r"([AB])_k(\d+)", p.stem)
        if m:
            v, k = m.group(1), int(m.group(2))
            ex |= {(v, k + d) for d in (-1, 0, 1)}
    return ex


def is_gameplay(path, bg):
    """Battle view vs menu / deck / end screen: the untinted strip below the river matches arena_bg.
    Over the 1290 keyframes the median diff is <30 (942 frames) or >60 (348); nothing in between."""
    im = cv2.imread(str(path), cv2.IMREAD_REDUCED_COLOR_4)
    if im is None:
        return False
    b = cv2.resize(bg, (im.shape[1], im.shape[0])).astype(np.int16)
    return np.median(np.abs(im[312:375].astype(np.int16) - b[312:375]).max(2)) < 35


def source_frames(src="key"):
    """src "key": frames/{A,B}/k*.jpg (key = keyframe number). src "extra": frames/extra/{A,B}/t*.jpg from
    extra_frames.py (key = time in ms; already >= 4 s from every real_val frame)."""
    ex = val_exclusions()
    bg = cv2.imread(str(ROOT / "arena_bg.png"))
    out = []
    for v in ("A", "B"):
        if src == "extra":
            for p in sorted((ROOT / "frames/extra" / v).glob("t*.jpg")):
                if is_gameplay(p, bg):
                    out.append((v, int(p.stem[1:]), p))
            continue
        for p in sorted((ROOT / "frames" / v).glob("k*.jpg")):
            k = int(p.stem[1:])
            if (v, k) not in ex and is_gameplay(p, bg):
                out.append((v, k, p))
    return out


BADGE_MAX_DIFF = 45


def verify_badges(img, badges, tpl):
    """find_badges_fast at 0.9 also fires on pale icy textures (Ice Golem body, ice spirits, king tower): ~500
    false blue badges in the Ice Golem frames, all at score 0.90-0.92 with median pixel diff to the template
    72-90 (10-90 pct), vs 14-24 for real badges. Keep a badge only if its pixels really look like the template."""
    out = []
    for t, x, y, sc in badges:
        al = tpl[t][..., 3] > 100
        patch = img[y:y + al.shape[0], x:x + al.shape[1]]
        if patch.shape[:2] != al.shape:
            continue
        d = np.abs(patch.astype(np.int16) - tpl[t][..., :3].astype(np.int16)).max(2)[al]
        if np.median(d) < BADGE_MAX_DIFF:
            out.append((t, x, y, sc))
    return out


def overlap_frac(b, others):
    x0, y0, x1, y1 = b
    area = max(1, (x1 - x0) * (y1 - y0))
    cov = np.zeros((int(y1 - y0), int(x1 - x0)), bool)
    for o in others:
        ox0, oy0 = int(max(o[0], x0) - x0), int(max(o[1], y0) - y0)
        ox1, oy1 = int(min(o[2], x1) - x0), int(min(o[3], y1) - y0)
        if ox1 > ox0 and oy1 > oy0:
            cov[oy0:oy1, ox0:ox1] = True
    return cov.sum() / area


def clean_mask(m):
    m = m.astype(np.uint8)
    n, lab, st, _ = cv2.connectedComponentsWithStats(m, 8)
    if n <= 1:
        return None
    big = 1 + int(np.argmax(st[1:, cv2.CC_STAT_AREA]))
    m = (lab == big).astype(np.uint8)
    # fill holes
    inv = (1 - m).astype(np.uint8)
    n2, lab2, _, _ = cv2.connectedComponentsWithStats(inv, 4)
    border = set(np.unique(np.concatenate([lab2[0], lab2[-1], lab2[:, 0], lab2[:, -1]])))
    for i in range(1, n2):
        if i not in border:
            m[lab2 == i] = 1
    return m


def run(a):
    import gc

    import torch
    from ultralytics import SAM, YOLO
    sizes = json.loads((ROOT / "sizes.json").read_text())
    yolo, sam = YOLO(str(YOLO_W)), SAM(str(SAM_W))
    names = yolo.names
    tpl = load_badges()
    bh, bw = tpl["red"].shape[:2]
    bg = cv2.imread(str(ROOT / "arena_bg.png")).astype(np.int16)
    frames = source_frames(a.src)
    only = set(a.only.split(",")) if a.only else None
    index = json.loads((OUT / "index.json").read_text()) if a.append else []
    done = {(r.get("src", "key"), r["video"], r["key"]) for r in index if not only or r["cls"] in only}
    frames = [f for f in frames if (a.src, f[0], f[1]) not in done]  # resume an interrupted append run
    if a.limit:
        frames = frames[:: max(1, len(frames) // a.limit)][: a.limit]
    print(f"{len(frames)} source frames")
    OUT.mkdir(exist_ok=True)
    stats = {}
    for fi, (v, k, p) in enumerate(frames):
        img = cv2.imread(str(p))
        if img is None or img.shape[1] != 1180:
            continue
        r = yolo.predict(img, imgsz=1280, conf=CONF_RARE, device="mps", verbose=False)[0]
        dets = [(names[int(c)], float(s), b.tolist()) for c, s, b in
                zip(r.boxes.cls.cpu(), r.boxes.conf.cpu(), r.boxes.xyxy.cpu())]
        all_boxes = [d[2] for d in dets]
        keep = []
        for i, (cls, s, b) in enumerate(dets):
            if s < (CONF_RARE if cls in RARE else CONF):
                continue
            if only and cls not in only:
                continue
            h = b[3] - b[1]
            if cls in sizes and not (0.5 * sizes[cls] <= h <= 1.7 * sizes[cls]):
                continue  # replay/zoomed view or a bad box (sizes.json is the median crop; poses vary)
            if b[1] < ARENA_Y[0] or b[3] > ARENA_Y[1]:
                continue
            if overlap_frac(b, all_boxes[:i] + all_boxes[i + 1:]) > MAX_OVERLAP:
                continue
            keep.append((cls, s, b))
        if not keep:
            continue
        badges = verify_badges(img, find_badges_fast(img, tpl, thresh=0.9, coarse=0.86), tpl)
        pad = 6
        prompts = [[b[0] - pad, b[1] - pad, b[2] + pad, b[3] + pad] for _, _, b in keep]
        res = sam(img, bboxes=prompts, device="mps", verbose=False)[0]
        masks = res.masks.data.cpu().numpy() if res.masks is not None else []
        H, W = img.shape[:2]
        hud_of = []  # per badge: full-frame mask of the badge + its HP bar (real pixels)
        bmask = (tpl["red"][..., 3] > 100)
        for team, x, y, _ in badges:
            hm = np.zeros((H, W), bool)
            hm[y:y + bh, x:x + bw] = bmask[:min(bh, H - y), :min(bw, W - x)]
            # HP bar: columns right of the badge whose middle band differs from the empty arena
            band = slice(y + bh // 4, y + 3 * bh // 4)
            xe = x + bw - 2
            while xe < min(W, x + bw + 140):  # columns whose middle band is HP-bar coloured
                d = np.abs(img[band, xe].astype(np.int16)[:, None, :] - BAR_COLS[None]).max(2).min(1)
                if (d < 45).mean() < 0.6:
                    break
                xe += 1
            if xe - (x + bw) > 12:
                hm[y + bh // 4 - 4:y + 3 * bh // 4 + 4, x + bw - 2:xe] = True
            hud_of.append(hm)
        for (cls, s, b), m in zip(keep, masks):
            x0, y0, x1, y1 = [int(round(t)) for t in (b[0] - pad, b[1] - pad, b[2] + pad, b[3] + pad)]
            x0, y0 = max(0, x0), max(0, y0)
            # own badge = nearest badge just above the box. Badge rules (CLAUDE.md): enemy troops always
            # show one, friendly troops only once damaged, buildings always.
            cx = (b[0] + b[2]) / 2
            near = [(abs(x + bw / 2 - cx) + abs(y + bh - b[1]), i) for i, (t, x, y, _) in enumerate(badges)
                    if b[1] - 70 <= y + bh <= b[1] + 50 and b[0] - 60 <= x + bw / 2 <= b[2] + 20]
            own = min(near)[1] if near else None
            team = CLASS_TEAM.get(cls) or (badges[own][0] if own is not None else None)
            why = None
            if own is not None and badges[own][0] != team:
                why = "team mismatch"  # wrong class, or the badge belongs to a neighbour
            elif own is None and ((team == "red" and cls != "building_mega_bomb") or cls in BUILDINGS):
                why = "no badge"  # these always show one: likely a false detection
            if why:
                stats[why] = stats.get(why, 0) + 1
                continue
            hud = np.zeros((H, W), bool)
            for i, hm in enumerate(hud_of):
                hud |= hm
            m = m[y0:y1, x0:x1] > 0.5
            others = np.zeros((H, W), bool)
            for i, hm in enumerate(hud_of):
                if i != own:
                    others |= hm
            carved = (m & others[y0:y1, x0:x1]).sum() / max(1, m.sum())
            m = m & ~hud[y0:y1, x0:x1]
            # trim the background rim SAM leaves: near the mask edge, drop pixels that match the empty
            # arena (arena_bg) or are plain grass green
            patch = img[y0:y1, x0:x1]
            bgp = bg[y0:y1, x0:x1]
            tinted = (bgp * 0.64 + np.array((26, 18, 219)) * 0.36).astype(np.int16)  # enemy-half deploy tint
            diff = np.minimum(np.abs(patch.astype(np.int16) - bgp).max(2), np.abs(patch.astype(np.int16) - tinted).max(2))
            hsv = cv2.cvtColor(patch, cv2.COLOR_BGR2HSV)
            grass = (hsv[..., 0] >= 33) & (hsv[..., 0] <= 52) & (hsv[..., 1] > 110) & (hsv[..., 2] > 120)
            mu = m.astype(np.uint8)
            rim = (mu - cv2.erode(mu, np.ones((9, 9), np.uint8))) > 0
            m = m & ~(rim & ((diff < 22) | grass))
            m = cv2.morphologyEx(m.astype(np.uint8), cv2.MORPH_OPEN, np.ones((3, 3), np.uint8)) > 0
            m = clean_mask(m)
            why = None
            if m is None:
                why = "empty"
            else:
                box_area = (b[2] - b[0]) * (b[3] - b[1])
                fill = m.sum() / max(1, box_area)
                edge = np.concatenate([m[0], m[-1], m[:, 0], m[:, -1]]).mean()  # mask on the padded border = leak
                if fill < 0.22:
                    why = "too empty"
                elif fill > 0.97:
                    why = "fills box"
                elif edge > 0.12:
                    why = "leaks"
                elif carved > 0.04:
                    why = "under other badge"
            stats[why or "ok"] = stats.get(why or "ok", 0) + 1
            if why:
                continue
            # full-frame unit mask + own badge/bar, cropped to their union
            full = np.zeros((H, W), bool)
            full[y0:y0 + m.shape[0], x0:x0 + m.shape[1]] = m > 0
            uy, ux = np.nonzero(full)
            ubox = [int(ux.min()), int(uy.min()), int(ux.max()) + 1, int(uy.max()) + 1]
            if own is not None:
                full |= hud_of[own]
            ys, xs = np.nonzero(full)
            cx0, cy0, cx1, cy1 = xs.min(), ys.min(), xs.max() + 1, ys.max() + 1
            mm = full[cy0:cy1, cx0:cx1].astype(np.uint8)
            crop = img[cy0:cy1, cx0:cx1]
            a_ = cv2.GaussianBlur(mm.astype(np.float32), (0, 0), 0.8)  # soft 1-px edge
            a_ = np.clip(a_ * 1.6 - 0.3, 0, 1) * (cv2.dilate(mm, np.ones((3, 3), np.uint8)) > 0)
            rgba = np.dstack([crop, (a_ * 255).astype(np.uint8)])
            d = OUT / cls
            d.mkdir(exist_ok=True)
            fn = f"{v}_k{k:04d}_{len(index):05d}.png" if a.src == "key" else f"{v}_t{k:07d}_{len(index):05d}.png"
            cv2.imwrite(str(d / fn), rgba)
            # unit = body box inside the cutout (label); the rest of the cutout is its badge / HP bar
            extra = {} if a.src == "key" else {"src": a.src}  # default-run index entries stay as before
            index.append(dict(file=f"{cls}/{fn}", cls=cls, conf=round(s, 3), team=team, video=v, key=k, **extra,
                              unit=[ubox[0] - int(cx0), ubox[1] - int(cy0), ubox[2] - int(cx0), ubox[3] - int(cy0)],
                              has_badge=own is not None, frame_xy=[int(cx0), int(cy0)]))
        # MPS keeps every intermediate buffer cached; on an 8 GB Mac that grows into swap and the run slows
        # from ~1.5 s to ~60 s per frame. Freeing the cache changes no numbers.
        del res, masks
        gc.collect()
        if torch.backends.mps.is_available():
            torch.mps.empty_cache()
        if (fi + 1) % 25 == 0:
            print(f"{fi + 1}/{len(frames)} frames  {len(index)} cutouts  {stats}", flush=True)
            (OUT / "index.json").write_text(json.dumps(index, indent=0))  # partial, survives a stop
    (OUT / "index.json").write_text(json.dumps(index, indent=0))
    per = {}
    for r in index:
        per[r["cls"]] = per.get(r["cls"], 0) + 1
    print("done:", len(index), "cutouts", stats)
    print(json.dumps(dict(sorted(per.items())), indent=1))


def sheets(a):
    index = json.loads((OUT / "index.json").read_text())
    rev = OUT / "review"
    rev.mkdir(exist_ok=True)
    by = {}
    for r in index:
        by.setdefault(r["cls"], []).append(r)
    T = 170
    for cls, rs in sorted(by.items()):
        tiles = []
        for r in rs[:60]:
            im = cv2.imread(str(OUT / r["file"]), cv2.IMREAD_UNCHANGED)
            h, w = im.shape[:2]
            s = min((T - 22) / h, (T - 6) / w, 1.0)
            im = cv2.resize(im, (max(1, int(w * s)), max(1, int(h * s))), interpolation=cv2.INTER_AREA)
            yy, xx = np.mgrid[:T, :T]
            t = np.where((((xx // 10) + (yy // 10)) % 2)[..., None] == 0, 225, 175).astype(np.float32).repeat(3, 2)
            y0, x0 = (T - 18 - im.shape[0]) // 2, (T - im.shape[1]) // 2
            al = im[..., 3:4].astype(np.float32) / 255
            t[y0:y0 + im.shape[0], x0:x0 + im.shape[1]] = im[..., :3] * al + t[y0:y0 + im.shape[0], x0:x0 + im.shape[1]] * (1 - al)
            t = t.astype(np.uint8)
            col = {"red": (60, 60, 230), "blue": (230, 150, 40)}.get(r["team"], (90, 90, 90))
            cv2.rectangle(t, (0, T - 18), (T, T), col, -1)
            cv2.putText(t, f"{Path(r['file']).stem[-5:]} {r['conf']:.2f}", (3, T - 4), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (255, 255, 255), 1)
            tiles.append(t)
        C = 10
        tiles += [np.full((T, T, 3), 255, np.uint8)] * ((-len(tiles)) % C)
        sheet = np.vstack([np.hstack(tiles[i:i + C]) for i in range(0, len(tiles), C)])
        hdr = np.full((34, sheet.shape[1], 3), 30, np.uint8)
        cv2.putText(hdr, f"{cls}: {len(rs)} cutouts (first {min(60, len(rs))}); strip colour = team from badge",
                    (8, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
        cv2.imwrite(str(rev / f"{cls}.jpg"), np.vstack([hdr, sheet]), [cv2.IMWRITE_JPEG_QUALITY, 88])
    print("sheets ->", rev)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("cmd", choices=["run", "sheets"])
    p.add_argument("--limit", type=int, default=0)
    p.add_argument("--src", choices=["key", "extra"], default="key")
    p.add_argument("--only", default="", help="comma-separated classes to cut (others are still used for overlap)")
    p.add_argument("--append", action="store_true", help="add to the existing index.json instead of replacing it")
    a = p.parse_args()
    run(a) if a.cmd == "run" else sheets(a)
