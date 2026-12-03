"""Render a simulated match over the real arena background (demo / step-7 gate).

    python sim/render.py [--out sim_demo.mp4] [--us trainer|random|model:<path>] [--seed 0]

Draws every unit as a team-coloured disc at its tile position (arena_map.tile_to_px), with
its name and HP bar; towers show HP. Also writes <out>.png: tower-HP curves over time.
"""
import argparse
import sys
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).parent.parent))
from arena_map import tile_to_px  # noqa: E402
from sim.bot import RandomBot, TrainerBot  # noqa: E402
from sim.engine import Game  # noqa: E402

SHORT = {"Giant": "Giant", "DarkWitch": "NWitch", "Bat": "bat", "ElectroWizard": "EWiz", "DarkPrince": "DPrince",
         "Firecracker": "Fcrack", "Balloon": "Balloon", "BalloonBomb": "bomb", "InfernoTower": "Inferno", "Xbow": "XBow",
         "ElixirGolem1": "EGolem", "ElixirGolem2": "Golemite", "ElixirGolem4": "blob", "IceGolemite": "IceGolem",
         "Witch": "Witch", "Skeleton": "skel", "IceSpirits": "IceSpirit"}


def draw(bg, g):
    im = bg.copy()
    for u in sorted([u for u in g.units if u.alive], key=lambda u: u.flying):
        x, y = tile_to_px(u.x, u.y)
        x, y = int(x), int(y)
        col = (230, 140, 40) if u.team == 0 else (60, 60, 230)
        r = int(max(10, u.radius * 55))
        if u.tower:
            cv2.putText(im, f"{max(0, int(u.hp))}", (x - 40, y + 8), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 0, 0), 5)
            cv2.putText(im, f"{max(0, int(u.hp))}", (x - 40, y + 8), cv2.FONT_HERSHEY_SIMPLEX, 0.9, col, 2)
            continue
        if u.deploy > 0:
            cv2.circle(im, (x, y), r, col, 2)
        else:
            cv2.circle(im, (x, y), r, col, -1)
            cv2.circle(im, (x, y), r, (255, 255, 255) if u.flying else (0, 0, 0), 2)
        f = max(0.0, u.hp / u.max_hp)
        cv2.rectangle(im, (x - r, y - r - 12), (x + r, y - r - 5), (40, 40, 40), -1)
        cv2.rectangle(im, (x - r, y - r - 12), (x - r + int(2 * r * f), y - r - 5), col, -1)
        if u.name not in ("Bat", "Skeleton", "ElixirGolem4"):
            cv2.putText(im, SHORT.get(u.name, u.name), (x - r, y + r + 20), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 0), 4)
            cv2.putText(im, SHORT.get(u.name, u.name), (x - r, y + r + 20), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 1)
    for p in getattr(g, "projectiles", []):  # projectiles in flight: small yellow dots
        x, y = tile_to_px(p["x"], p["y"])
        cv2.circle(im, (int(x), int(y)), 7, (0, 230, 255), -1)
    for p in getattr(g, "sparks", []):       # Firecracker shrapnel: orange dots
        x, y = tile_to_px(p["x"], p["y"])
        cv2.circle(im, (int(x), int(y)), 6, (0, 140, 255), -1)
    for u in g.units:                        # charging Dark Prince: ring
        if u.alive and getattr(u, "charging", False):
            x, y = tile_to_px(u.x, u.y)
            cv2.circle(im, (int(x), int(y)), int(u.radius * 55) + 10, (0, 255, 255), 3)
    m, s = divmod(max(0, int(180 - g.t)) if g.t < 180 else int(g.t - 180), 60)
    label = f"{m}:{s:02d}" + (" OT" if g.t >= 180 else "")
    cv2.rectangle(im, (0, 2090), (1180, 2556), (40, 30, 20), -1)
    cv2.putText(im, f"time {label}   elixir us {g.elixir[0]:.1f}  enemy {g.elixir[1]:.1f}", (30, 2160),
                cv2.FONT_HERSHEY_SIMPLEX, 1.1, (255, 255, 255), 2)
    cv2.putText(im, f"crowns us {g.crowns(0)} - {g.crowns(1)} enemy", (30, 2220), cv2.FONT_HERSHEY_SIMPLEX, 1.1,
                (255, 255, 255), 2)
    cv2.putText(im, "hand: " + ", ".join(g.hand(0)), (30, 2280), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (230, 200, 160), 2)
    for k, (t, team, card, cx, cy) in enumerate(g.log[-4:][::-1]):
        cv2.putText(im, f"{t:5.1f}s {'us   ' if team == 0 else 'enemy'} {card}", (30, 2340 + 45 * k),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.9, (230, 140, 40) if team == 0 else (90, 90, 240), 2)
    return im


class ModelPlayer:
    def __init__(self, path):
        from sb3_contrib import MaskablePPO
        from sim.env import CREnv, DECISION_DT
        self.model, self.every, self.next_t = MaskablePPO.load(path), DECISION_DT, 0.0
        self.env = CREnv(noise={"p_drop": 0.05, "sigma": 0.3, "p_swap": 0.02})  # same obs noise as training

    def act(self, g):
        if g.t + 1e-9 < self.next_t:
            return
        self.next_t = g.t + self.every
        self.env.game = g
        a, _ = self.model.predict(self.env._obs(), action_masks=self.env.action_masks(), deterministic=True)
        a = int(a)
        if a:
            slot, rest = divmod(a - 1, 32 * 18)
            row, col = divmod(rest, 18)
            g.play(0, slot, col, row)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--out", default="sim_demo.mp4")
    p.add_argument("--us", default="trainer")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--fps", type=int, default=20)
    p.add_argument("--speed", type=float, default=2.0, help="game seconds per video second")
    a = p.parse_args()
    bg = cv2.imread(str(Path(__file__).parent.parent / "arena_bg.png"))
    g = Game(seed=a.seed)
    us = (ModelPlayer(a.us.split(":", 1)[1]) if a.us.startswith("model:") else
          RandomBot(team=0, seed=a.seed) if a.us == "random" else TrainerBot(team=0, seed=a.seed))
    them = TrainerBot(team=1, seed=a.seed + 1)
    W, H = 590, 1278
    vw = cv2.VideoWriter(a.out, cv2.VideoWriter_fourcc(*"mp4v"), a.fps, (W, H))
    every = a.speed / a.fps
    next_frame, hist = 0.0, []
    while not g.done:
        us.act(g); them.act(g); g.step()
        hist.append((g.t, [max(0, g.towers[k].hp) for k in sorted(g.towers)]))
        if g.t >= next_frame:
            vw.write(cv2.resize(draw(bg, g), (W, H), interpolation=cv2.INTER_AREA))
            next_frame += every
    for _ in range(a.fps * 2):
        vw.write(cv2.resize(draw(bg, g), (W, H), interpolation=cv2.INTER_AREA))
    vw.release()
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    t = [h[0] for h in hist]; keys = sorted(g.towers)
    fig, ax = plt.subplots(figsize=(7, 4))
    for i, k in enumerate(keys):
        ax.plot(t, [h[1][i] for h in hist], label=f"{'us' if k[0] == 0 else 'enemy'} {k[1]}",
                color=("tab:blue" if k[0] == 0 else "tab:red"), ls={"left": "-", "right": "--", "king": ":"}[k[1]])
    ax.set_xlabel("game time (s)"); ax.set_ylabel("tower HP"); ax.legend(fontsize=8); ax.grid(alpha=0.3)
    ax.set_title(f"sim: {a.us} (us) vs TrainerBot — winner: {['us', 'enemy'][g.winner] if g.winner is not None else 'draw'}")
    fig.tight_layout(); fig.savefig(Path(a.out).with_suffix(".png"), dpi=120)
    print(a.out, "winner", g.winner, "t", round(g.t), "crowns", g.crowns(0), g.crowns(1))


if __name__ == "__main__":
    main()
