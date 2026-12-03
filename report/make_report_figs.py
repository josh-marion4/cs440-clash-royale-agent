"""Report figures -> report/  (python -I report/make_report_figs.py [--only name,...])

  map_per_class.png     real_val mAP50 per class: atlas-sprite model vs real-cutout model
  detections_real.jpg   new detector on real frames (real_val; green = hand label, coloured = prediction)
  synth_compare.jpg     synthetic frame from atlas sprites vs from real SAM cutouts, next to a real frame
  cutouts.jpg           examples of real SAM cutouts per class
  pipeline.png          system diagram
  rl_*.png              RL curves copied from rl_runs/
"""
import argparse
import json
import re
import shutil
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "report"
BLUE, ORANGE = "#257de0", "#f47230"   # dataviz default categorical slots 1, 2 (validated palette)
TEXT, TEXT2 = "#191919", "#666666"


def read_metrics(f):
    rows = {}
    for line in Path(f).read_text(errors="ignore").splitlines():
        m = re.match(r"^\s*([a-z_]+)\s+(\d+)\s+(\d+)\s+([\d.]+)\s+([\d.]+)\s+([\d.]+)\s+([\d.]+)\s*$", line)
        if m:
            rows[m.group(1)] = dict(images=int(m.group(2)), inst=int(m.group(3)), p=float(m.group(4)),
                                    r=float(m.group(5)), map50=float(m.group(6)), map5095=float(m.group(7)))
    return rows


def map_per_class():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    old, new = read_metrics(ROOT / "yolo_results_atlas/real_val_metrics.txt"), read_metrics(ROOT / "yolo_results/real_val_metrics.txt")
    cls = sorted([c for c in new if c != "all"], key=lambda c: new[c]["map50"])
    y = np.arange(len(cls))
    fig, ax = plt.subplots(figsize=(8, 7.2))
    h = 0.38
    ax.barh(y + h / 2 + 0.01, [old[c]["map50"] for c in cls], h - 0.02, color=ORANGE, label=f"atlas sprites (all {old['all']['map50']:.3f})")
    ax.barh(y - h / 2 - 0.01, [new[c]["map50"] for c in cls], h - 0.02, color=BLUE, label=f"real SAM cutouts (all {new['all']['map50']:.3f})")
    ax.set_yticks(y, [f"{c}  (n={new[c]['inst']})" for c in cls], color=TEXT, fontsize=9)
    ax.set_xlim(0, 1.05); ax.set_xlabel("mAP50 on 150 hand-labelled real frames", color=TEXT2)
    for c in ("top", "right"):
        ax.spines[c].set_visible(False)
    ax.grid(axis="x", alpha=0.25); ax.set_axisbelow(True)
    ib = cls.index("bats")
    ax.annotate("label-convention mismatch:\nmodel finds 158/165 bats", (new["bats"]["map50"] + 0.07, ib), va="center",
                fontsize=8, color=TEXT2)
    ax.legend(loc="lower right", frameon=False, fontsize=9)
    ax.set_title("YOLOv8s detector, real-frame accuracy per class", color=TEXT, loc="left")
    fig.tight_layout(); fig.savefig(OUT / "map_per_class.png", dpi=150); plt.close(fig)
    rows = ["| class | n | atlas mAP50 | real-cutout mAP50 | change |", "|---|---|---|---|---|"]
    for c in ["all"] + cls[::-1]:
        rows.append(f"| {c} | {new[c]['inst']} | {old[c]['map50']:.3f} | {new[c]['map50']:.3f} | {new[c]['map50'] - old[c]['map50']:+.3f} |")
    (OUT / "map_table.md").write_text("\n".join(rows) + "\n")


def detections_real():
    from ultralytics import YOLO
    m = YOLO(str(ROOT / "yolo_results/synth/weights/best.pt"))
    names = (ROOT / "real_val/classes.txt").read_text().split()
    picks = ["A_k0110", "B_k0136", "B_k0333", "A_k0379"]
    imgs = sorted((ROOT / "real_val/images").glob("*.jpg"))
    chosen = [p for p in imgs if p.stem in picks] or imgs[::40][:4]
    if len(chosen) < 4:
        chosen = (chosen + [p for p in imgs[::37] if p not in chosen])[:4]
    tiles = []
    for p in chosen:
        im = cv2.imread(str(p)); H, W = im.shape[:2]
        lf = ROOT / "real_val/labels" / (p.stem + ".txt")
        for l in lf.read_text().split("\n") if lf.exists() else []:
            if l.strip():
                c, x, yy, w, h = map(float, l.split())
                cv2.rectangle(im, (int((x - w / 2) * W), int((yy - h / 2) * H)), (int((x + w / 2) * W), int((yy + h / 2) * H)), (80, 220, 80), 2)
        r = m.predict(im, imgsz=1280, conf=0.35, verbose=False, device="mps")[0]
        for (x0, y0, x1, y1), k, s in zip(r.boxes.xyxy.tolist(), r.boxes.cls.tolist(), r.boxes.conf.tolist()):
            col = (40, 110, 240)
            cv2.rectangle(im, (int(x0), int(y0)), (int(x1), int(y1)), col, 3)
            cv2.putText(im, f"{r.names[int(k)]} {s:.2f}", (int(x0), int(y0) - 6), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 4)
            cv2.putText(im, f"{r.names[int(k)]} {s:.2f}", (int(x0), int(y0) - 6), cv2.FONT_HERSHEY_SIMPLEX, 0.8, col, 2)
        tiles.append(cv2.resize(im[250:2080], (590, 915)))
    sheet = np.hstack(tiles)
    hdr = np.full((50, sheet.shape[1], 3), 255, np.uint8)
    cv2.putText(hdr, "Real frames (real_val): orange = detector (conf>=0.35), green = hand label", (12, 34),
                cv2.FONT_HERSHEY_SIMPLEX, 0.9, (25, 25, 25), 2)
    cv2.imwrite(str(OUT / "detections_real.jpg"), np.vstack([hdr, sheet]), [cv2.IMWRITE_JPEG_QUALITY, 90])


def synth_compare():
    real = sorted((ROOT / "real_val/images").glob("*.jpg"))[20]
    atlas = ROOT / "report/assets/synth_atlas_000510.jpg"  # one frame kept from the deleted atlas dataset
    new = ROOT / "synth_ds/images/train/synth_000510.jpg"
    tiles = []
    for p, t in ((atlas, "synthetic: atlas sprites (rejected)"), (new, "synthetic: real SAM cutouts + effects"), (real, "real footage")):
        im = cv2.imread(str(p)); im = cv2.resize(im[250:2080], (590, 915))
        bar = np.full((44, 590, 3), 255, np.uint8)
        cv2.putText(bar, t, (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.75, (25, 25, 25), 2)
        tiles.append(np.vstack([bar, im]))
    cv2.imwrite(str(OUT / "synth_compare.jpg"), np.hstack(tiles), [cv2.IMWRITE_JPEG_QUALITY, 90])


def cutouts():
    index = json.loads((ROOT / "real_cutouts/index.json").read_text())
    rej = {c: set(v) for c, v in json.loads((ROOT / "cutout_rejects.json").read_text()).items() if not c.startswith("_")}
    show = ["balloon", "giant", "snowman", "dark_witch", "black_knight", "witch", "golemite", "ice_spirits",
            "building_inferno_tower", "building_xbow", "bats", "elixir_drop"]
    T, per = 150, 8
    rows = []
    for c in show:
        rs = [r for r in index if r["cls"] == c and int(Path(r["file"]).stem[-5:]) not in rej.get(c, ())]
        rs = rs[:: max(1, len(rs) // per)][:per]
        row = []
        for r in rs:
            im = cv2.imread(str(ROOT / "real_cutouts" / r["file"]), cv2.IMREAD_UNCHANGED)
            h, w = im.shape[:2]; s = min((T - 8) / h, (T - 8) / w)
            im = cv2.resize(im, (max(1, int(w * s)), max(1, int(h * s))), interpolation=cv2.INTER_AREA)
            t = np.full((T, T, 3), 236, np.float32)
            y0, x0 = (T - im.shape[0]) // 2, (T - im.shape[1]) // 2
            a = im[..., 3:4] / 255.0
            t[y0:y0 + im.shape[0], x0:x0 + im.shape[1]] = im[..., :3] * a + t[y0:y0 + im.shape[0], x0:x0 + im.shape[1]] * (1 - a)
            row.append(t.astype(np.uint8))
        row += [np.full((T, T, 3), 255, np.uint8)] * (per - len(row))
        lab = np.full((T, 230, 3), 255, np.uint8)
        cv2.putText(lab, c, (8, T // 2 + 6), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (25, 25, 25), 2)
        rows.append(np.hstack([lab] + row))
    cv2.imwrite(str(OUT / "cutouts.jpg"), np.vstack(rows), [cv2.IMWRITE_JPEG_QUALITY, 90])


def pipeline():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.patches import FancyBboxPatch
    boxes = [  # (x, y, text, group)
        (0.5, 3, "Screen recordings\n(iPhone, 60 fps)", 0), (0.5, 0.4, "APK data\n(TOML / CSV stats)", 0),
        (3, 3.85, "SAM 2.1 cutouts\nof real units", 1), (3, 2.75, "Synthetic frames\n+ effects, occlusion", 1),
        (3, 1.6, "Badge tracker,\ntower-HP & elixir bars", 1), (5.5, 3.3, "YOLOv8s detector\n(18 classes)", 1),
        (8, 2.4, "Observation\n(units, towers,\nelixir, time, hand)", 2), (3, 0.4, "Simulator\n(engine + pathing)", 2),
        (5.5, 0.4, "League: MaskablePPO\nmain + exploiter, PFSP", 2), (8, 0.4, "Policy -> tap\n(live agent)", 2),
    ]
    cols = {0: "#eeeeee", 1: "#cce3fd", 2: "#ffe0cc"}
    fig, ax = plt.subplots(figsize=(11, 5)); ax.set_xlim(-0.55, 9.1); ax.set_ylim(-0.6, 4.6); ax.axis("off")
    pos = {}
    for x, y, t, g in boxes:
        ax.add_patch(FancyBboxPatch((x - 0.95, y - 0.42), 1.9, 0.84, boxstyle="round,pad=0.03,rounding_size=0.08",
                                    fc=cols[g], ec="#888888", lw=1))
        ax.text(x, y, t, ha="center", va="center", fontsize=8.5, color=TEXT); pos[t.split("\n")[0]] = (x, y)
    arrows = [("Screen recordings", "SAM 2.1 cutouts"), ("SAM 2.1 cutouts", "Synthetic frames"),
              ("Synthetic frames", "YOLOv8s detector"), ("Screen recordings", "Badge tracker,"),
              ("YOLOv8s detector", "Observation"), ("Badge tracker,", "Observation"), ("APK data", "Simulator"),
              ("Simulator", "League: MaskablePPO"), ("League: MaskablePPO", "Policy -> tap"), ("Observation", "Policy -> tap")]
    for a, b in arrows:
        (x0, y0), (x1, y1) = pos[a], pos[b]
        ax.annotate("", (x1 - 0.95 * np.sign(x1 - x0) if abs(x1 - x0) > 0.1 else x1, y1 + (0.42 if y0 > y1 and abs(x1 - x0) < 0.1 else 0)),
                    (x0 + 0.95 * np.sign(x1 - x0) if abs(x1 - x0) > 0.1 else x0, y0 - (0.42 if y0 > y1 and abs(x1 - x0) < 0.1 else 0)),
                    arrowprops=dict(arrowstyle="->", color="#666666", lw=1.2))
    ax.text(-0.45, 4.4, "grey = data   blue = vision   orange = decision making", fontsize=8.5, color=TEXT2)
    fig.tight_layout(); fig.savefig(OUT / "pipeline.png", dpi=150); plt.close(fig)


def rl_copies():
    for src, dst in (("rl_runs/rl_comparison.png", "rl_comparison.png"), ("rl_runs/ppo_bc/winrate.png", "rl_ppo_bc_winrate.png"),
                     ("rl_runs/ppo_trade/winrate.png", "rl_ppo_trade_winrate.png")):
        if (ROOT / src).exists():
            shutil.copy(ROOT / src, OUT / dst)


def league():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    AQUA = "#00b894"
    ex = json.loads((ROOT / "rl_runs/exploiter/winrate.json").read_text())
    mn = json.loads((ROOT / "rl_runs/main_league/winrate.json").read_text())
    fig, axs = plt.subplots(1, 2, figsize=(10, 3.6), sharey=True)
    def curve(ax, log, keys, title):
        for k, (lab, col) in keys.items():
            xs = [e["steps"] / 1e6 for e in log if k in e]; ys = [e[k] for e in log if k in e]
            ax.plot(xs, ys, color=col, lw=2, marker="o", ms=5, label=lab)
        ax.set_title(title, loc="left", fontsize=10, color=TEXT); ax.set_xlabel("training steps (millions)", color=TEXT2)
        ax.grid(alpha=0.25); ax.set_ylim(0, 1)
        for c in ("top", "right"):
            ax.spines[c].set_visible(False)
        ax.legend(frameon=False, fontsize=8, loc="upper left")
    pk = [k for k in ex[0] if "ppo_bc" in k][0]
    curve(axs[0], ex, {pk: ("vs frozen ppo_bc (its target)", BLUE), "trainer": ("vs TrainerBot (our deck)", ORANGE)},
          "(a) Exploiter, enemy deck: win rate")
    curve(axs[1], mn, {"trainer": ("vs TrainerBot", BLUE), "counter": ("vs CounterBot", ORANGE), "exploiter": ("vs final exploiter", AQUA)},
          "(b) Main agent (from ppo_bc), PFSP fine-tune: win rate")
    axs[0].set_ylabel("win rate (40-game evals; last = 100)", color=TEXT2)
    fig.tight_layout(); fig.savefig(OUT / "league_curves.png", dpi=150); plt.close(fig)


def scratch2():
    """PPO from scratch on the corrected sim (overnight 2026-12-03, stopped at 5M): win rate and net trade."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    log = json.loads((ROOT / "rl_runs/ppo_scratch2_p1/winrate.json").read_text())
    s = [e["steps"] / 1e6 for e in log]
    fig, axs = plt.subplots(1, 2, figsize=(10, 3.4))
    axs[0].plot(s, [e["win"] for e in log], color=BLUE, lw=2, marker="o", ms=5)
    axs[0].set_ylim(0, 1); axs[0].set_ylabel("win rate vs TrainerBot (20 games)", color=TEXT2)
    axs[0].set_title("(a) Win rate", loc="left", fontsize=10, color=TEXT)
    axs[1].plot(s, [e["trade"] for e in log], color=BLUE, lw=2, marker="o", ms=5)
    axs[1].axhline(0, color=TEXT2, lw=0.8); axs[1].set_ylabel("net elixir trade per game", color=TEXT2)
    axs[1].set_title("(b) Net elixir trade (value destroyed minus value lost)", loc="left", fontsize=10, color=TEXT)
    for ax in axs:
        ax.set_xlabel("training steps (millions)", color=TEXT2); ax.grid(alpha=0.25)
        for c in ("top", "right"):
            ax.spines[c].set_visible(False)
    fig.tight_layout(); fig.savefig(OUT / "rl_scratch2.png", dpi=150); plt.close(fig)


def main():
    p = argparse.ArgumentParser(); p.add_argument("--only", default=""); a = p.parse_args()
    OUT.mkdir(exist_ok=True)
    fns = dict(map_per_class=map_per_class, synth_compare=synth_compare, cutouts=cutouts, pipeline=pipeline,
               rl=rl_copies, detections_real=detections_real, league=league, scratch2=scratch2)
    for n, f in fns.items():
        if not a.only or n in a.only.split(","):
            f(); print("ok", n)


if __name__ == "__main__":
    main()
