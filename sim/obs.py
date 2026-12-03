"""Shared observation + action mask, used by the sim env, imitation learning and the live agent.

A *view* is a plain dict: everything the policy sees, from either the simulator or the screen:
    units      [(cls, team, x, y, hp)]  cls = detector class name or None (unknown), team = +1 us / -1 enemy,
                                         x, y = float tiles (arena_map grid), hp = fraction 0..1
    towers     6 HP fractions in TOWER_ORDER (ours L/R/K, enemy L/R/K)
    elixir     our elixir 0..10
    t          seconds since the match started
    hand       our 4 cards (sim card names, e.g. "Witch"), next_card: the 5th
    deck       (optional) the 8 cards of the side being played; default our deck. Hand slots are one-hot
               over THIS deck, so the same layout serves the enemy-deck agent (league self-play)
    towers_down enemy princess towers we destroyed, e.g. ("left",)  (opens placement pockets)
    opp_plays  (optional) the opponent's cards in the order played (None = not observed); opp_deck its 8 cards.
               -> opponent_cycle(): the card cycle is an exact queue (user, 2026-12-02), so after 4 observed plays
               the opponent's hand is exactly the 4 cards not among its last 4 plays, and its next card is the card
               it played 4 plays ago

build_obs(view, noise, rng) -> float32[OBS_DIM]   (layout documented in sim/env.py)
legal_mask(hand, elixir, towers_down) -> bool[N_ACTIONS]
decode(action) -> None (wait) or (slot, col, row);  encode(slot, col, row) -> action
"""
import numpy as np

from arena_map import placeable_grid
from sim.engine import CARDS, DATA, REGULATION

MAX_UNITS = 40
CLASSES = sorted(set(DATA["vision_class"].values()))
CLS_IDX = {c: i for i, c in enumerate(CLASSES)}
OUR = DATA["our_deck"]
CARD_IDX = {c: i for i, c in enumerate(OUR)}
N_TILES = 32 * 18
N_ACTIONS = 1 + 4 * N_TILES
UNIT_F = 2 + len(CLASSES) + 3
TOWER_ORDER = [(0, "left"), (0, "right"), (0, "king"), (1, "left"), (1, "right"), (1, "king")]
OBS_DIM = MAX_UNITS * UNIT_F + 6 + 3 + 5 * len(OUR) + 2 * len(OUR)  # + opponent hand / next-card beliefs


def opponent_cycle(opp_deck, plays):
    """Beliefs over the opponent's 8 cards: (P(in hand), P(next card)). The last 4 plays sit at the back of the
    queue in play order (a played card needs 4 more plays to return), so with >= 4 plays both are exact. With k < 4
    plays the k played cards are in the queue; the other 8-k cards hold the 4 hand cards (P = 4/(8-k)) and the
    next card (uniform). plays=None (not observed, e.g. live play) -> uninformed 0.5 / 1/8."""
    n = len(opp_deck)
    if plays is None:
        return np.full(n, 0.5, np.float32), np.full(n, 1.0 / n, np.float32)
    idx = {c: i for i, c in enumerate(opp_deck)}
    hand, nxt = np.zeros(n, np.float32), np.zeros(n, np.float32)
    last = list(plays[-4:])
    if len(plays) >= 4:
        for c in opp_deck:
            if c not in last:
                hand[idx[c]] = 1.0
        nxt[idx[last[0]]] = 1.0
        return hand, nxt
    rest = [c for c in opp_deck if c not in last]
    for c in rest:
        hand[idx[c]] = 4.0 / len(rest)
        nxt[idx[c]] = 1.0 / len(rest)
    return hand, nxt


def view_from_game(g, team=0):
    """View of a simulator Game from `team`'s side. Team 1 is MIRRORED (rows flipped, y -> 32 - y; own towers
    first), so either side sees itself at the bottom exactly as team 0 does. Columns are not flipped (the
    engine's placement for team 1 is flipud of team 0's), so act with mirror_row() on the chosen row."""
    my = (lambda y: y) if team == 0 else (lambda y: 32.0 - y)
    units = [(DATA["vision_class"][u.name], 1 if u.team == team else -1, u.x, my(u.y), max(0.0, u.hp / u.max_hp))
             for u in g.units if u.alive and not u.tower and u.name in DATA["vision_class"]]
    order = TOWER_ORDER if team == 0 else [(1 - t, s) for t, s in TOWER_ORDER]
    towers = [max(0, g.towers[t].hp) / g.towers[t].max_hp for t in order]
    v = dict(units=units, towers=towers, elixir=g.elixir[team], t=g.t, hand=g.hand(team),
             next_card=g.next_card(team), towers_down=g.towers_down(team),
             opp_plays=[c for _, tm, c, _, _ in g.log if tm != team], opp_deck=g.decks[1 - team])
    if team != 0:
        v["deck"] = g.decks[team]
    return v


def mirror_row(row, team):
    """Row in the policy's (mirrored) frame -> engine row for `team`."""
    return row if team == 0 else 31 - row


def build_obs(view, noise=None, rng=None):
    nz = noise or {}
    units = sorted(view["units"], key=lambda u: (u[2] - 9) ** 2 + (u[3] - 29) ** 2)  # nearest our king first
    U = np.zeros((MAX_UNITS, UNIT_F), np.float32)
    k = 0
    for cls, team, x, y, hp in units:
        if k >= MAX_UNITS:
            break
        if nz.get("p_drop") and rng.random() < nz["p_drop"]:
            continue
        if nz.get("p_swap") and rng.random() < nz["p_swap"]:
            cls = rng.choice(CLASSES)
        if nz.get("sigma"):
            x += rng.gauss(0, nz["sigma"]); y += rng.gauss(0, nz["sigma"])
        if nz:
            hp = round(hp * 10) / 10
        U[k, 0] = 1
        U[k, 1] = 1 if team > 0 else -1
        if cls is not None:
            U[k, 2 + CLS_IDX[cls]] = 1
        U[k, -3] = np.clip(x / 18, 0, 1); U[k, -2] = np.clip(y / 32, 0, 1); U[k, -1] = hp
        k += 1
    misc = [view["elixir"] / 10, min(1.0, view["t"] / 240), 1.0 if view["t"] >= REGULATION else 0.0]
    idx = CARD_IDX if view.get("deck") is None else {c: i for i, c in enumerate(view["deck"])}
    hand = np.zeros((5, len(OUR)), np.float32)
    for i, c in enumerate(list(view["hand"]) + [view["next_card"]]):
        if c is not None:
            hand[i, idx[c]] = 1
    opp_deck = view.get("opp_deck") or (DATA["enemy_deck"] if view.get("deck") is None else OUR)
    oh, on = opponent_cycle(opp_deck, view.get("opp_plays"))
    return np.concatenate([U.ravel(), np.asarray(view["towers"], np.float32), misc, hand.ravel(), oh, on]).astype(np.float32)


_GRID_CACHE = {}


def _grid(kind, towers_down, card=None):
    key = (kind, tuple(sorted(towers_down)), card)
    if key not in _GRID_CACHE:
        _GRID_CACHE[key] = placeable_grid(kind, key[1], card).reshape(-1).astype(bool)
    return _GRID_CACHE[key]


def legal_mask(hand, elixir, towers_down=()):
    m = np.zeros(N_ACTIONS, bool)
    m[0] = True
    for slot, card in enumerate(hand):
        if card is not None and CARDS[card]["cost"] <= elixir:
            m[1 + slot * N_TILES: 1 + (slot + 1) * N_TILES] = _grid(CARDS[card]["kind"], towers_down, card)
    return m


def decode(action):
    if not action:
        return None
    slot, rest = divmod(int(action) - 1, N_TILES)
    row, col = divmod(rest, 18)
    return slot, col, row


def encode(slot, col, row):
    return 1 + slot * N_TILES + row * 18 + col
