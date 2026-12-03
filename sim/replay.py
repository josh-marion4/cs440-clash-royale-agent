"""Step-7 gate: replay real card placements from footage in the simulator, compare tower HP.

    python -I sim/replay.py --video B --match 1 [--video-out tracks/replay_B1.mp4]

Placements come from analyze_tracks.py plays (tracks/plays.json: time since match start,
team, tile, detected class); real tower HP from tower_hp.py (tracks/towers_<video>.json).
Each placement is forced into the sim at its time (card moved into the hand, elixir topped up
to its cost, nearest legal tile). Known gaps: spells (Fireball, Arrows, Earthquake, Zap) leave
no badge, so they are missing; plays whose class was not fitted are skipped.
Writes tracks/replay_<video><match>.png: sim (dashed) vs real (solid) tower-HP fraction curves.
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(ROOT))
from sim.engine import CARDS, DT, Game  # noqa: E402

CLASS_CARD = {"witch": "Witch", "snowman": "IceGolemite", "elixir_golem": "ElixirGolem", "building_xbow": "Xbow",
              "building_inferno_tower": "InfernoTower", "ice_spirits": "IceSpirits",
              "giant": "Giant", "dark_witch": "DarkWitch", "electro_wizard": "ElectroWizard",
              "black_knight": "DarkPrince", "firecracker_dl": "Firecracker", "balloon": "Balloon"}
KEYS = [("enemy_left", (1, "left")), ("enemy_right", (1, "right")), ("enemy_king", (1, "king")),
        ("our_left", (0, "left")), ("our_right", (0, "right")), ("our_king", (0, "king"))]


def force_play(g, team, card, col, row):
    q = g.queue[team]
    q.remove(card)
    q.insert(0, card)
    g.elixir[team] = max(g.elixir[team], CARDS[card]["cost"])
    legal = g.placeable(team, card)
    rs, cs = np.nonzero(legal)
    k = int(np.argmin((cs + 0.5 - col) ** 2 + (rs + 0.5 - row) ** 2))
    return g.play(team, 0, int(cs[k]), int(rs[k]))


def real_curves(video, t0, t1):
    rec = json.loads((ROOT / "tracks" / f"towers_{video}.json").read_text())
    rec = [r for r in rec if t0 <= r["t"] <= t1 and r.get("view")]
    t = np.array([r["t"] - t0 for r in rec])
    out = {}
    for name, _ in KEYS:
        v = np.array([np.nan if r.get(name) is None else r[name] for r in rec], float)
        if name == "enemy_king":
            # bar hidden until the king is damaged: hidden = full while both princesses stand
            v = np.where(np.isnan(v), 1.0, v)
        else:
            # missing bar after it was low = destroyed; otherwise occluded -> carry forward
            last = 1.0
            for i in range(len(v)):
                if np.isnan(v[i]):
                    v[i] = 0.0 if last < 0.15 else last
                last = v[i]
        # running median over 5 samples (effects / units over the bar)
        v = np.array([np.median(v[max(0, i - 2):i + 3]) for i in range(len(v))])
        out[name] = v
    return t, out


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--video", default="B")
    p.add_argument("--match", type=int, default=1)
    p.add_argument("--video-out", default="")
    a = p.parse_args()
    d = json.loads((ROOT / "tracks" / f"{a.video}.json").read_text())
    m0, m1 = d["matches"][a.match]
    plays = [e for e in json.loads((ROOT / "tracks" / "plays.json").read_text())
             if e["video"] == a.video and e["match"] == a.match]
    usable = [e for e in plays if CLASS_CARD.get(e["cls"])]
    print(f"match {a.video}{a.match}: {m1 - m0:.0f} s, {len(plays)} plays, {len(usable)} with a card class")
    g = Game(seed=0)
    hist, i, vw = [], 0, None
    if a.video_out:
        import cv2
        from sim.render import draw
        bg = cv2.imread(str(ROOT / "arena_bg.png"))
        vw = cv2.VideoWriter(a.video_out, cv2.VideoWriter_fourcc(*"mp4v"), 10, (590, 1278))
    usable.sort(key=lambda e: e["t"])
    n_ok = 0
    while not g.done and g.t < m1 - m0:
        while i < len(usable) and usable[i]["t"] <= g.t + 1e-9:
            e = usable[i]
            n_ok += force_play(g, 0 if e["team"] == "blue" else 1, CLASS_CARD[e["cls"]], e["col"], e["row"])
            i += 1
        g.step()
        hist.append((g.t, {n: max(0, g.towers[k].hp) / g.towers[k].max_hp for n, k in KEYS}))
        if vw is not None and int(round(g.t / DT)) % 2 == 0:
            vw.write(cv2.resize(draw(bg, g), (590, 1278)))
    if vw is not None:
        vw.release()
    print(f"placed {n_ok}/{len(usable)}")
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    tr, real = real_curves(a.video, m0, m1)
    fig, axs = plt.subplots(2, 1, figsize=(9, 6), sharex=True)
    for ax, side in zip(axs, ("enemy", "our")):
        for name, _ in KEYS:
            if not name.startswith(side):
                continue
            c = {"left": "tab:blue", "right": "tab:orange", "king": "tab:green"}[name.split("_")[1]]
            ax.plot(tr, real[name], color=c, lw=2, label=f"real {name}")
            ax.plot([h[0] for h in hist], [h[1][name] for h in hist], color=c, ls="--", lw=1.5, label=f"sim {name}")
        ax.set_ylabel("HP fraction"); ax.set_ylim(-0.05, 1.05); ax.grid(alpha=0.3); ax.legend(fontsize=7, ncol=3)
        ax.set_title(f"{side} towers")
    for e in usable:
        axs[0 if e["team"] == "blue" else 1].axvline(e["t"], color="gray", alpha=0.25, lw=1)
    axs[1].set_xlabel("seconds since match start (grey = detected placements attacking these towers)")
    fig.suptitle(f"replay {a.video} match {a.match}: real (solid) vs sim (dashed); spells not replayed")
    fig.tight_layout()
    out = ROOT / "tracks" / f"replay_{a.video}{a.match}.png"
    fig.savefig(out, dpi=110)
    print(out)


if __name__ == "__main__":
    main()
