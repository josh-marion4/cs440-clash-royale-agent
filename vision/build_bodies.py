"""Build the clean body-crop set the synth generator uses.

Reads sliced/<troop>/ (from review_sheets.py), picks body crops by group
(body_groups.json, default group 0), then applies crop_fixes.json:
    exclude        troops to leave out entirely (effects, spells)
    min_rel_area   drop crops smaller than this fraction of the troop's median area
    keep           {troop: [idx]}  use exactly these crops, ignoring groups
    drop           {troop: [idx]}  remove these crops
    rot90          {troop: {idx: k}} rotate crop by k*90 deg counter-clockwise
    split_by_area  {troop: [[min_area, class], ...]} split one sheet into classes
idx is the _NNN number in the crop file name.

Usage:
    python -I vision/build_bodies.py [--sliced sliced] [--out bodies]
Output: bodies/<class>/*.png + index.json (file, src, area).
"""
import argparse
import json
import shutil
from pathlib import Path

import numpy as np
from PIL import Image


def crop_idx(fn):
    return int(fn.rsplit("_", 1)[-1].split(".")[0])


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--sliced", default="sliced")
    p.add_argument("--out", default="bodies")
    p.add_argument("--body-groups", default="body_groups.json")
    p.add_argument("--fixes", default="crop_fixes.json")
    a = p.parse_args()
    groups_cfg = json.loads(Path(a.body_groups).read_text()) if Path(a.body_groups).is_file() else {}
    fx = json.loads(Path(a.fixes).read_text())
    out = Path(a.out)
    for d in out.glob("*"):
        if d.is_dir() and d.name != "audit":
            shutil.rmtree(d)
    out.mkdir(exist_ok=True)

    classes = {}
    for tdir in sorted(p for p in Path(a.sliced).iterdir() if p.is_dir() and p.name != "review"):
        troop = tdir.name
        if troop in fx.get("exclude", []) or not (tdir / "index.json").exists():
            continue
        recs = json.loads((tdir / "index.json").read_text())
        if troop in fx.get("keep", {}):
            want = set(fx["keep"][troop])
            recs = [r for r in recs if crop_idx(r["file"]) in want]
        else:
            g = set(groups_cfg.get(troop, [0]))
            recs = [r for r in recs if r.get("group", 0) in g]
        if recs and fx.get("min_rel_area"):
            med = float(np.median([r["area"] for r in recs]))
            recs = [r for r in recs if r["area"] >= fx["min_rel_area"] * med]
        drop = set(fx.get("drop", {}).get(troop, []))
        rot = {int(k): v for k, v in fx.get("rot90", {}).get(troop, {}).items()}
        split = fx.get("split_by_area", {}).get(troop)
        for r in recs:
            i = crop_idx(r["file"])
            if i in drop:
                continue
            cls = troop
            if split:
                cls = [c for lo, c in split if r["area"] >= lo][-1]
            im = np.array(Image.open(tdir / r["file"]).convert("RGBA"))
            if i in rot:
                im = np.ascontiguousarray(np.rot90(im, rot[i]))
            cdir = out / cls
            cdir.mkdir(exist_ok=True)
            fn = f"{cls}_{troop}_{i:03d}.png"
            Image.fromarray(im).save(cdir / fn)
            classes.setdefault(cls, []).append({"file": fn, "src": f"{troop}/{r['file']}", "idx": i,
                                                "area": r["area"], "rot90": rot.get(i, 0)})
    for cls, recs in classes.items():
        (out / cls / "index.json").write_text(json.dumps(recs, indent=1))
    print(f"{len(classes)} classes:", ", ".join(f"{c}({len(r)})" for c, r in sorted(classes.items())))


if __name__ == "__main__":
    main()
