"""Scripted opponents for the simulator.

TrainerBot: a rule-based stand-in for the training-camp bot (Trainer Cheddar II), playing the
enemy deck as team 1 (top). Rules, to be refined from footage placements later:
  * Defend: if our (team-0) troops are on its half, drop a defender in front of them (or a
    spell on a clump of >=3 units / a building).
  * Attack: otherwise, with enough elixir (cost + random reserve), play a tank at the back
    or bridge of a random lane, then supporting troops behind it.
RandomBot: random legal play every few seconds (sanity baseline). Either side can use it.
"""
import math
import random

import numpy as np

from sim.engine import CARDS

TANKS = {"Giant", "Balloon", "ElixirGolem", "IceGolemite"}
SPELLS_SWARM = {"Arrows", "Zap"}
SPELLS_BIG = {"Fireball", "Earthquake"}


def _legal_tiles(game, team, card):
    g = game.placeable(team, card)
    rs, cs = np.nonzero(g)
    return list(zip(cs.tolist(), rs.tolist()))


def _nearest_legal(game, team, card, x, y):
    tiles = _legal_tiles(game, team, card)
    if not tiles:
        return None
    return min(tiles, key=lambda t: (t[0] + 0.5 - x) ** 2 + (t[1] + 0.5 - y) ** 2)


class TrainerBot:
    def __init__(self, team=1, seed=None, think_every=0.5):
        self.team, self.rng, self.every, self.next_t = team, random.Random(seed), think_every, 0.0
        self.reserve = self.rng.uniform(0, 3)

    def own_half(self, y):
        return y < 15 if self.team == 1 else y >= 17

    def act(self, game):
        if game.t < self.next_t:
            return
        self.next_t = game.t + self.every
        me, el = self.team, game.elixir[self.team]
        hand = game.hand(me)
        foes = [u for u in game.units if u.alive and u.team != me and not u.tower]
        invaders = [u for u in foes if self.own_half(u.y) or abs(u.y - (15 if me == 1 else 17)) < 3]
        affordable = [i for i, c in enumerate(hand) if CARDS[c]["cost"] <= el]
        if not affordable:
            return
        if invaders:
            cx = sum(u.x for u in invaders) / len(invaders); cy = sum(u.y for u in invaders) / len(invaders)
            clump = sum(math.hypot(u.x - cx, u.y - cy) < 2.5 for u in invaders)
            for i in affordable:
                c = hand[i]
                if (c in SPELLS_SWARM and clump >= 3) or (c in SPELLS_BIG and (clump >= 2 or any(u.building for u in invaders))):
                    tgt = max(invaders, key=lambda u: u.max_hp) if c in SPELLS_BIG else invaders[0]
                    if game.play(me, i, int(min(17, max(0, tgt.x))), int(min(31, max(0, tgt.y)))):
                        return
            troops = [i for i in affordable if CARDS[hand[i]]["kind"] != "spell"]
            if troops:
                i = self.rng.choice(troops)
                dy = -3 if me == 1 else 3  # place between invaders and own towers
                t = _nearest_legal(game, me, hand[i], cx, cy + dy)
                if t and game.play(me, i, *t):
                    return
            return
        self.act_attack(game, me, el, hand, affordable)

    def act_attack(self, game, me, el, hand, affordable):
        """No invaders: with enough elixir, a tank (or troop) at the back or bridge of a random lane."""
        if el < 6 + self.reserve:
            return
        self.reserve = self.rng.uniform(0, 3)
        lane_x = self.rng.choice([3.5, 14.5])
        tanks = [i for i in affordable if hand[i] in TANKS]
        others = [i for i in affordable if CARDS[hand[i]]["kind"] == "troop"]
        pick = tanks or others
        if not pick:
            return
        i = self.rng.choice(pick)
        back = self.rng.random() < 0.5
        y = (2.0 if back else 13.5) if me == 1 else (29.5 if back else 18.0)
        t = _nearest_legal(game, me, hand[i], lane_x, y)
        if t:
            game.play(me, i, *t)


SWARM_UNITS = {"Skeleton", "IceSpirits", "ElixirGolem2", "ElixirGolem3", "Bat"}
TANK_UNITS = {"ElixirGolem1", "IceGolemite", "Giant", "Balloon"}
NO_DEFEND = {"Giant", "Balloon"}  # win conditions are never used as defenders


class CounterBot(TrainerBot):
    """TrainerBot that makes bridge spam cost elixir (2026-11-29, user-approved, for the trade-reward
    fine-tune). With the old TrainerBot, dumping cards at the bridge won +7.3 elixir/game for ppo_bc;
    a first version of this bot (defenders far back at row 8, Fireball only on X-Bow/Witch, attacks
    blocked while our units sat at the river) was WEAKER (ppo_bc +19.6/game, 91% wins). This version:
      * Spells, as TrainerBot (Arrows/Zap on >=3 clumped invaders, Fireball on >=2 or a building)
        plus Arrows on >=2 clumped small units and Fireball on an X-Bow or a Witch with skeletons.
      * Troops only once an invader has crossed onto its half (or an X-Bow threatens from the river):
        the counter for what is attacking (tank -> Dark Prince > Night Witch > E-Wiz; swarm ->
        Firecracker > E-Wiz > Dark Prince; else the cheapest non-win-condition troop), dropped
        2.5 tiles behind the invaders so its tower shoots them too. Never Giant/Balloon on defence.
      * Attack the other lane with a tank at the bridge when it would leak (>= 8 elixir) or the
        opponent is low (< 3 elixir, read from the game: a real player estimates it) and it has >= 5.
      * Counter-push: support surviving own troops on its half when it has >= 4.
      * Otherwise TrainerBot's attack."""

    def act(self, game):
        if game.t < self.next_t:
            return
        self.next_t = game.t + self.every
        me, el = self.team, game.elixir[self.team]
        hand = game.hand(me)
        affordable = [i for i, c in enumerate(hand) if CARDS[c]["cost"] <= el]
        if not affordable:
            return
        foes = [u for u in game.units if u.alive and u.team != me and not u.tower]
        mine = [u for u in game.units if u.alive and u.team == me and not u.tower and not u.building]
        river = 15 if me == 1 else 17
        near = [u for u in foes if self.own_half(u.y) or abs(u.y - river) < 3]
        crossed = [u for u in foes if self.own_half(u.y)]
        fwd = -1 if me == 1 else 1  # towards own side

        def play(i, x, y):
            t = _nearest_legal(game, me, hand[i], x, y)
            return bool(t) and game.play(me, i, *t)

        def first(names):
            for n in names:
                for i in affordable:
                    if hand[i] == n:
                        return i
            return None

        def clump_at(units, r=2.5):
            best = max(units, key=lambda u: sum(math.hypot(u.x - v.x, u.y - v.y) < r for v in units))
            return best, sum(math.hypot(best.x - v.x, best.y - v.y) < r for v in units)

        if near:
            swarm = [u for u in near if u.name in SWARM_UNITS]
            # spells: TrainerBot's rules + targeted ones
            tgt, n = clump_at(near)
            xbow = [u for u in near if u.name == "Xbow"]
            witch = [u for u in near if u.name == "Witch"]
            if xbow or (witch and sum(u.name == "Skeleton" for u in near) >= 2) or n >= 2 or any(u.building for u in near):
                i = first(["Fireball"])
                t = (xbow or witch or [tgt])[0]
                if i is not None and (xbow or witch or n >= 2 or t.building) and game.play(me, i, int(t.x), int(t.y)):
                    return
            if swarm:
                st, sn = clump_at(swarm)
                if sn >= 2 or n >= 3:
                    i = first(["Arrows"])
                    if i is not None and game.play(me, i, int(st.x), int(st.y)):
                        return
            threats = crossed + xbow
            if threats:
                cx = sum(u.x for u in threats) / len(threats)
                cy = sum(u.y for u in threats) / len(threats)
                names = [u.name for u in threats]
                if any(nm in TANK_UNITS for nm in names):
                    order = ["DarkPrince", "DarkWitch", "ElectroWizard", "Firecracker"]
                elif any(nm in SWARM_UNITS for nm in names):
                    order = ["Firecracker", "ElectroWizard", "DarkPrince", "DarkWitch"]
                else:
                    order = sorted({hand[i] for i in affordable if CARDS[hand[i]]["kind"] == "troop"
                                    and hand[i] not in NO_DEFEND}, key=lambda c: CARDS[c]["cost"])
                i = first(order)
                if i is not None and play(i, cx, cy + fwd * 2.5):
                    return
        # attack the other lane: would leak, or the opponent is low
        tanks = [i for i in affordable if hand[i] in TANKS]
        if tanks and (el >= 8 or (game.elixir[1 - me] < 3 and el >= 5)):
            left = sum(1 for u in foes if u.x < 9)
            lane_x = 3.5 if left <= len(foes) - left else 14.5
            if play(self.rng.choice(tanks), lane_x, 13.5 if me == 1 else 18.0):
                return
        if near:
            return  # keep elixir for the defence
        # counter-push: support surviving own troops on its half
        pushing = [u for u in mine if self.own_half(u.y)]
        if pushing and el >= 4:
            lead = max(pushing, key=lambda u: u.y) if me == 1 else min(pushing, key=lambda u: u.y)
            sup = [i for i in affordable if CARDS[hand[i]]["kind"] == "troop" and hand[i] not in NO_DEFEND]
            if sup and play(self.rng.choice(sup), lead.x, lead.y + fwd * 2.0):
                return
        self.act_attack(game, me, el, hand, affordable)


class RandomBot:
    def __init__(self, team=1, seed=None, every=2.0):
        self.team, self.rng, self.every, self.next_t = team, random.Random(seed), every, 0.0

    def act(self, game):
        if game.t < self.next_t:
            return
        self.next_t = game.t + self.every
        hand = game.hand(self.team)
        aff = [i for i, c in enumerate(hand) if CARDS[c]["cost"] <= game.elixir[self.team]]
        if not aff:
            return
        i = self.rng.choice(aff)
        tiles = _legal_tiles(game, self.team, hand[i])
        if tiles:
            game.play(self.team, i, *self.rng.choice(tiles))
