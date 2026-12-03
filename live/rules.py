"""Placement rules on top of the RL policy (live play only; the sim/training is unchanged).

Why: the PPO policy learned to dump every card at the bridge (63% of its sim plays on tiles (3,17) /
(14,17)); that exploit wins against our TrainerBot in our simulator but not in the real game.
The policy still decides WHEN and WHICH card (its action probabilities); these rules decide WHERE a
card may go, per the user's play (2026-11-29):

  Inferno Tower  defensive, only against an enemy Giant or Balloon on the field     rows 18-23, cols 3-14
  X-Bow          exclusively offensive                                               rows 17-19 in a lane
  Elixir Golem   at the bridge when the opponent is low on elixir, never into enemy troops
  Ice Golem      our half                                                            rows 17-31
  Witch          our half, behind our tank if one is on the field                    rows 18-25
  Ice Spirit     on / just in front of enemy units on our half                       within 2 tiles of one
  Zap            centred on enemy units (our Inferno needs no reset)                 >=1 enemy within 2.5 tiles
  Earthquake     on groups of enemy troops                                           >=2 enemies within 3.5 tiles

Tiles are additionally weighted by where the user placed the card in the footage (tracks/plays.json,
mirrored left/right, Gaussian 1.5 tiles), for cards with enough data.
The final choice is the argmax over {wait} + allowed plays of policy_prob * tile_weight.
"""
import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).parent.parent
ROWS, COLS = 32, 18
OUR_TANKS = {"snowman", "elixir_golem", "golemite"}
ENEMY_COST = {"giant": 5, "balloon": 5, "dark_witch": 4, "electro_wizard": 4, "black_knight": 4, "firecracker_dl": 3}
HEATMAP_CLASS = {"InfernoTower": "building_inferno_tower", "Witch": "witch", "IceGolemite": "snowman"}

_r, _c = np.mgrid[:ROWS, :COLS]
TC, TR = _c + 0.5, _r + 0.5  # tile centres


def _box(r0, r1, cols):
    g = np.zeros((ROWS, COLS), bool)
    for c0, c1 in cols:
        g[r0:r1 + 1, c0:c1 + 1] = True
    return g


ZONES = {
    "InfernoTower": _box(18, 23, [(3, 14)]),
    "Xbow": _box(17, 19, [(1, 6), (11, 16)]),
    "ElixirGolem": _box(17, 18, [(2, 4), (13, 15)]),
    "IceGolemite": _box(17, 31, [(0, 17)]),
    "Witch": _box(18, 25, [(0, 17)]),
}


def _heatmaps():
    try:
        plays = json.loads((ROOT / "tracks/plays.json").read_text())
    except FileNotFoundError:
        return {}
    out = {}
    for card, cls in HEATMAP_CLASS.items():
        pts = [(e["col"], e["row"]) for e in plays if e["team"] == "blue" and e.get("cls") == cls]
        if len(pts) < 10:
            continue
        pts += [(COLS - c, r) for c, r in pts]  # mirror lanes
        h = np.zeros((ROWS, COLS))
        for c, r in pts:
            h += np.exp(-((TC - c) ** 2 + (TR - r) ** 2) / (2 * 1.5 ** 2))
        out[card] = 0.3 + 0.7 * h / h.max()  # floor: other allowed tiles stay possible
    return out


HEAT = _heatmaps()


class OpponentElixir:
    """Estimate of the opponent's elixir: +1/2.8 s (x2 in the last 60 s), minus the cost of each new
    enemy card seen (a class count rising above its max of the last 4 s). Spells are invisible to the
    detector, so this over-estimates when they cast Fireball/Arrows."""

    def __init__(self):
        self.e, self.t, self.hist, self.pending = 5.0, None, [], {}

    def update(self, t, units, regulation=180):
        if self.t is not None:
            self.e = min(10.0, self.e + (2.0 if t >= regulation - 60 else 1.0) / 2.8 * (t - self.t))
        self.t = t
        cnt = {}
        for cls, team, c, r, _ in units:
            # only units on the enemy half (rows < 15): new enemy cards are deployed there; units that
            # walked over to our side are old ones (avoids counting a re-detected unit as a new card)
            if team < 0 and cls in ENEMY_COST and r < 15:
                cnt[cls] = cnt.get(cls, 0) + 1
        recent = [c for tt, c in self.hist if t - tt <= 4.0]
        for cls in set(cnt) | set(self.pending):
            n = cnt.get(cls, 0)
            before = max([c.get(cls, 0) for c in recent], default=0)
            if n > before:
                # a rise must be seen on two consecutive updates (detector flicker / class mix-ups)
                if self.pending.get(cls) == n:
                    self.e = max(0.0, self.e - ENEMY_COST[cls] * (n - before))
                    self.pending.pop(cls)
                    self.hist.append((t, {**cnt}))
                    continue
                self.pending[cls] = n
            else:
                self.pending.pop(cls, None)
        confirmed = {k: v for k, v in cnt.items() if k not in self.pending}
        self.hist = [(tt, c) for tt, c in self.hist if t - tt <= 4.0] + [(t, confirmed)]
        return self.e


def allowed_tiles(card, view, opp_elixir):
    """(ROWS, COLS) bool grid of tiles where `card` may be played now (before the game's own legality)."""
    en = [(c, r, cls) for cls, team, c, r, _ in view["units"] if team < 0]
    ours = [(c, r, cls) for cls, team, c, r, _ in view["units"] if team > 0]

    def near(pts, rad):
        g = np.zeros((ROWS, COLS))
        for c, r, _ in pts:
            g += ((TC - c) ** 2 + (TR - r) ** 2) <= rad ** 2
        return g

    if card == "InfernoTower":
        return ZONES[card] if any(cls in ("giant", "balloon") for *_, cls in en) else np.zeros((ROWS, COLS), bool)
    if card == "Xbow":
        return ZONES[card]
    if card == "ElixirGolem":
        if opp_elixir >= 4.0:
            return np.zeros((ROWS, COLS), bool)
        return ZONES[card] & (near(en, 4.0) == 0)
    if card == "IceGolemite":
        return ZONES[card]
    if card == "Witch":
        tanks = [(c, r) for c, r, cls in ours if cls in OUR_TANKS]
        if tanks:
            g = np.zeros((ROWS, COLS), bool)
            for c, r in tanks:
                g |= (np.abs(TC - c) <= 1.5) & (TR - r >= 2) & (TR - r <= 4)
            return g & ZONES["IceGolemite"]
        return ZONES[card]
    if card == "IceSpirits":
        return near([p for p in en if p[1] >= 15], 2.0) > 0
    if card == "Zap":
        return near(en, 2.5) >= 1
    if card == "Earthquake":
        return near([p for p in en if not str(p[2]).startswith("building")], 3.5) >= 2
    return np.zeros((ROWS, COLS), bool)


def choose(probs, mask, view, opp_elixir):
    """probs: policy action probabilities (N_ACTIONS, legal-masked); mask: the game's legal mask.
    Returns (action, info). Action 0 = wait.

    The policy's probability mass is concentrated on bridge tiles, so tiles are NOT scored by the
    policy alone (the allowed ones would be ~0 and it would always wait). Instead:
      1. play-or-wait and which card: the policy's total probability per hand slot (over its legal
         tiles) vs its wait probability;
      2. where: among the tiles the rules allow, the best of policy_prob * heatmap weight (policy
         probability floored so the heatmap still decides when the policy put ~0 there).
    A card the policy wants but the rules forbid falls through to the next card the policy prefers
    over waiting; if none, wait."""
    n_tiles = ROWS * COLS
    p_wait = float(probs[0])
    slots = []
    for slot, card in enumerate(view["hand"]):
        if card is None:
            continue
        sl = slice(1 + slot * n_tiles, 1 + (slot + 1) * n_tiles)
        slots.append((float(probs[sl].sum()), slot, card, sl))
    slots.sort(reverse=True)
    info = {"p_wait": round(p_wait, 3), "wanted": [(c, round(p, 3)) for p, _, c, _ in slots]}
    for p_slot, slot, card, sl in slots:
        if p_slot <= p_wait:
            break  # the policy prefers waiting to any remaining card
        g = (allowed_tiles(card, view, opp_elixir).reshape(-1) & mask[sl])
        if not g.any():
            info.setdefault("blocked", []).append(card)
            continue
        w = HEAT.get(card, np.ones((ROWS, COLS))).reshape(-1)
        pt = probs[sl] / max(p_slot, 1e-9)
        score = (pt + 0.02) * w * g
        tile = int(np.argmax(score))
        return 1 + slot * n_tiles + tile, info
    return 0, info
