"""Clash Royale 1v1 simulator (step 7, first version).

Team 0 = us (bottom of the screen, rows 17-31), team 1 = enemy (top, rows 0-14).
Positions are float tiles (x = col, y = row) on the 32x18 grid of arena_map.py.
Stats come from sim/cards.json (python -I sim/cards.py). Movement/pushing is in
sim/pathing.py (swappable). Placement legality uses arena_map.placeable_grid.

Modelled from the TOMLs + the user's rules (2026-11-26):
  * Projectiles fly at their TOML Speed (tiles/min). Once an attack completes (load time for the
    first hit, then hit speed) the projectile keeps flying even if the attacker dies. Homing
    projectiles follow the target; if it dies mid-flight a single-target shot is wasted, a splash
    shot explodes at the last target position. Non-homing ones (Firecracker) fly to where the
    target was when fired.
  * Dark Prince: after 3 tiles of uninterrupted travel he charges (2x speed); the next hit deals
    charge damage. Starting an attack before 3 tiles resets the distance (locked in the attack
    animation). Only Zap cancels a charge. He jumps the river (same speed) when his target is a troop.
  * Firecracker recoil: pushed 1 tile away from its target on every shot (AttackPushBack).
  * Fireball pushback 1 tile away from the centre (units with IgnorePushback are exempt).
  * Arrows / Fireball travel from the caster's king tower at their projectile speed.
Still simplified: Firecracker shrapnel cone is a round splash at the impact point.
"""
import json
import math
import random
from pathlib import Path

import numpy as np

import sys
sys.path.insert(0, str(Path(__file__).parent.parent))
from arena_map import placeable_grid  # noqa: E402
from sim import pathing  # noqa: E402

DATA = json.loads((Path(__file__).parent / "cards.json").read_text())
U, CARDS = DATA["units"], DATA["cards"]
DT = 0.1
REGULATION, OVERTIME = 180.0, 60.0
K_ABSORB = 0.5  # credit for damage soaked, as a share of the soaked HP's elixir value (see Game.plays)
ELIXIR_RATE = 1 / 2.8

TOWER_POS = {  # (team, slot): (x, y, unit)
    (0, "left"): (3.5, 25.5, "PrincessTower"), (0, "right"): (14.5, 25.5, "PrincessTower"), (0, "king"): (9.0, 29.0, "KingTower"),
    (1, "left"): (3.5, 6.5, "PrincessTower"), (1, "right"): (14.5, 6.5, "PrincessTower"), (1, "king"): (9.0, 3.0, "KingTower"),
}


class Entity:
    _ids = 0

    def __init__(self, name, team, x, y, tower=None):
        s = U[name]
        Entity._ids += 1
        self.id, self.name, self.team, self.x, self.y, self.tower = Entity._ids, name, team, x, y, tower
        self.s = s
        self.hp = self.max_hp = s["hp"] + s.get("shield", 0)
        self.speed, self.radius, self.mass = s["speed"], s["radius"], s["mass"]
        self.flying, self.building = s["flying"], s["building"]
        self.alive = True
        self.value = 0.0  # elixir value for trade accounting: card cost / units deployed (set in Game.play)
        self.play_id = None  # index into Game.plays of the card play this unit came from (spawns inherit it)
        self.deploy = 0.0 if tower else s["deploy"]
        self.cooldown = 0.0      # fully loaded after deploy (wiki: all units deploy with their attack loaded)
        self.loaded = True       # until the first attack
        self.target = None
        self.stun = self.slow = 0.0
        self.spawn_t = s["spawn_every"] if s.get("spawn") else 0.0
        self.inferno_t = 0.0
        self.charge_dist, self.charging = 0.0, False   # Dark Prince
        self.active = tower != "king"  # king towers wait for activation

    def slow_factor(self):
        """Movement multiplier: slow (x0.65) and Dark Prince charge (x charge_mult)."""
        return (0.65 if self.slow > 0 else 1.0) * (self.s["charge_mult"] if self.charging else 1.0)


class Game:
    def __init__(self, seed=None, our_deck=None, enemy_deck=None):
        self.rng = random.Random(seed)
        self.t = 0.0
        self.units = []
        self.towers = {}
        for (team, slot), (x, y, n) in TOWER_POS.items():
            e = Entity(n, team, x, y, tower=slot)
            self.towers[(team, slot)] = e
            self.units.append(e)
        self.elixir = [5.0, 5.0]
        self.decks = [list(our_deck or DATA["our_deck"]), list(enemy_deck or DATA["enemy_deck"])]
        self.queue = []
        for d in self.decks:
            q = d[:]
            self.rng.shuffle(q)
            self.queue.append(q)
        self.pending_spells = []
        self.projectiles = []
        self.sparks = []
        self.done, self.winner = False, None
        self.log = []  # (t, team, card, x, y)
        self.trade = [0.0, 0.0]  # elixir value of enemy units destroyed BY each team (reward shaping)
        # Per-play credit (user, 2026-12-02): every card play has a ledger. dealt = damage share of enemy unit value
        # (dmg / max_hp x value, capped at the HP left), absorbed = K_ABSORB x the same share of the play's own units
        # hit by the enemy (a tank soaking for the Witch earns credit), lost = value of its units killed.
        self.plays = []
        self.credit = [0.0, 0.0]  # sum over each team's plays of dealt + absorbed (env reward shaping)
        self._src = None          # play id of the attack currently being resolved

    # ---- state helpers -------------------------------------------------
    def hand(self, team):
        return self.queue[team][:4]

    def next_card(self, team):
        return self.queue[team][4]

    def crowns(self, team):
        """Crowns won by `team` (enemy towers destroyed; king counts 3)."""
        o = 1 - team
        if not self.towers[(o, "king")].alive:
            return 3
        return sum(not self.towers[(o, s)].alive for s in ("left", "right"))

    def towers_down(self, team):
        """Which of `team`'s enemy princess towers are destroyed (for placement pockets)."""
        o = 1 - team
        return tuple(s for s in ("left", "right") if not self.towers[(o, s)].alive)

    def placeable(self, team, card):
        kind = CARDS[card]["kind"]
        g = placeable_grid(kind, self.towers_down(team), card)
        return g if team == 0 else np.flipud(g)

    def elixir_mult(self):
        return 2.0 if self.t >= REGULATION - 60 else 1.0

    # ---- actions --------------------------------------------------------
    def play(self, team, slot, col, row):
        """Play hand[slot] centred on tile (col,row). Returns False if illegal."""
        if self.done or slot >= 4:
            return False
        card = self.queue[team][slot]
        c = CARDS[card]
        if self.elixir[team] < c["cost"] or not self.placeable(team, card)[row, col]:
            return False
        self.elixir[team] -= c["cost"]
        self.queue[team].pop(slot)
        self.queue[team].append(card)
        x, y = col + 0.5, row + 0.5
        self.log.append((round(self.t, 1), team, card, x, y))
        pid = len(self.plays)
        self.plays.append(dict(team=team, card=card, x=x, y=y, t=round(self.t, 1), cost=c["cost"], dealt=0.0,
                               absorbed=0.0, lost=0.0))
        if c["kind"] == "spell":
            delay = c.get("delay", 0.0)
            if c.get("speed"):  # flies from the caster's king tower
                k = self.towers[(team, "king")]
                delay = math.hypot(x - k.x, y - k.y) / c["speed"]
            self.pending_spells.append(dict(t=self.t + delay, team=team, card=card, x=x, y=y, ticks=0, play=pid))
        else:
            for k in range(c["count"]):
                a = 2 * math.pi * k / max(1, c["count"])
                off = 0.0 if c["count"] == 1 else 0.5
                e = self.spawn(c["unit"], team, x + off * math.cos(a), y + off * math.sin(a), play_id=pid)
                e.value = c["cost"] / c["count"]  # spawns made later in battle stay worth 0
            if card == "ElectroWizard":  # deploy zap (TOML: radius 3.0, 75 x level, no tower damage)
                z = U["ElectroWizard"]["deploy_zap"]
                self._src = pid
                self.area_damage(team, x, y, z["radius"], z["damage"], stun=0.5, hits_air=True,
                                 tower_pct=z["tower_damage"] / max(1, z["damage"]))
                self._src = None
        return True

    def spawn(self, name, team, x, y, deploy=None, play_id=None):
        e = Entity(name, team, x, y)
        e.play_id = play_id
        if deploy is not None:
            e.deploy = deploy
        self.units.append(e)
        return e

    # ---- combat ----------------------------------------------------------
    def damage(self, target, amount, attacker_team):
        if not target.alive:
            return
        if target.tower == "king":
            target.active = True
        if not target.tower and target.value > 0:
            share = min(amount, max(0.0, target.hp)) / target.max_hp * target.value
            if self._src is not None:
                pl = self.plays[self._src]
                pl["dealt"] += share; self.credit[pl["team"]] += share
            if target.play_id is not None:
                pl = self.plays[target.play_id]
                pl["absorbed"] += K_ABSORB * share; self.credit[pl["team"]] += K_ABSORB * share
        target.hp -= amount
        if target.hp <= 0:
            self.kill(target, attacker_team)

    def kill(self, u, by_team):
        """by_team: the team that destroyed u, or None (building lifetime expiry: not a trade)."""
        u.alive = False
        s = u.s
        if by_team is not None and not u.tower and u.value:
            self.trade[by_team] += u.value
        if u.play_id is not None and not u.tower:
            self.plays[u.play_id]["lost"] += u.value
        src_before = self._src
        self._src = u.play_id  # death damage / death spawns belong to the dying unit's play
        if u.tower in ("left", "right"):
            self.towers[(u.team, "king")].active = True
        if s.get("death_spawn"):
            for k in range(s["death_n"]):
                self.spawn(s["death_spawn"], u.team, u.x + (k - 0.5) * 0.4, u.y, deploy=0.3, play_id=u.play_id)
        if s.get("death_damage"):
            self.area_damage(u.team, u.x, u.y, s["death_radius"], s["death_damage"], hits_air=not u.flying,
                             slow=s.get("death_slow", 0), ground=True)
        if s.get("elixir_on_death"):
            self.elixir[1 - u.team] = min(10, self.elixir[1 - u.team] + s["elixir_on_death"])
        self._src = src_before

    def area_damage(self, team, x, y, radius, dmg, stun=0.0, slow=0.0, freeze=0.0, hits_air=True, ground=True,
                    tower_pct=1.0, building_mult=1.0):
        for v in self.units:
            if v.alive and v.team != team and math.hypot(v.x - x, v.y - y) <= radius + v.radius:
                if v.flying and not hits_air or not v.flying and not ground:
                    continue
                d = dmg * (tower_pct if v.tower else (building_mult if v.building else 1.0))
                self.damage(v, d, team)
                v.stun = max(v.stun, stun, freeze)
                v.slow = max(v.slow, slow)

    def valid_target(self, u, v):
        if not v.alive or v.team == u.team:  # deploying / spawning units ARE targetable (user, 2026-12-02):
            return False                      # deploy time only locks their own movement and attacks
        s = u.s
        if s["buildings_only"] and not v.building:
            return False
        if v.flying and not s["hits_air"]:
            return False
        if not v.flying and not s["hits_ground"]:
            return False
        if v.tower == "king" and not v.active and False:
            return False
        return True

    def acquire(self, u):
        best, bd = None, 1e9
        sight = u.s["range"] + 0.5 if u.building else u.s["sight"]
        for v in self.units:
            if self.valid_target(u, v):
                d = math.hypot(v.x - u.x, v.y - u.y) - v.radius
                if d <= sight and d < bd:
                    best, bd = v, d
        if best is None and not u.building:
            # walk towards the nearest alive enemy tower on its lane (princess first, then king)
            o = 1 - u.team
            lane = "left" if u.x < 9 else "right"
            for slot in (lane, "left" if lane == "right" else "right", "king"):
                t = self.towers[(o, slot)]
                if t.alive and (slot == "king" or slot == lane or not self.towers[(o, lane)].alive):
                    best = t
                    break
            if best is None:
                best = self.towers[(o, "king")]
        return best

    def attack(self, u, v):
        s = u.s
        if s.get("inferno"):
            stage = min(2, int(u.inferno_t / 2.0))
            dmg = s["inferno"][stage]
        else:
            dmg = s["damage"]
        splash = s["splash"]
        if u.charging:  # Dark Prince charge hit: double damage, 360 deg splash 2.2
            dmg = s["charge_damage"] or dmg
            splash = s.get("charge_splash", splash)
        u.charging, u.charge_dist = False, 0.0
        u.loaded = False
        if s.get("attack_pushback"):  # Firecracker recoil, away from the target
            dx, dy = u.x - v.x, u.y - v.y
            n = math.hypot(dx, dy) or 1.0
            self.push(u, dx / n * s["attack_pushback"], dy / n * s["attack_pushback"])
        if s.get("proj_speed"):
            if s.get("kamikaze"):
                u.alive = False
            self.projectiles.append(dict(team=u.team, x=u.x, y=u.y, ox=u.x, oy=u.y, tx=v.x, ty=v.y, target=v, dmg=dmg,
                                         shrapnel=s.get("shrapnel"),
                                         speed=s["proj_speed"], homing=s["proj_homing"], splash=s["splash"],
                                         hits_air=s["hits_air"], ground=s["hits_ground"],
                                         freeze=s.get("freeze", 0), kamikaze=s.get("kamikaze", False),
                                         play=u.play_id))
            return
        self.hit(u.team, v, dmg, splash, s["hits_air"], s["hits_ground"], kamikaze=s.get("kamikaze"),
                 freeze=s.get("freeze", 0), src=u)

    def hit(self, team, v, dmg, splash, hits_air, ground, kamikaze=False, freeze=0.0, src=None, at=None):
        """Apply one attack's damage to target v (or, if v died in flight, at position `at`)."""
        x, y = (v.x, v.y) if v.alive or at is None else at
        if kamikaze:
            self.area_damage(team, x, y, splash or 1.5, dmg, freeze=freeze, hits_air=True)
            if src is not None:
                src.alive = False
            return
        if splash > 0:
            self.area_damage(team, x, y, splash, dmg, hits_air=hits_air, ground=ground)
        elif v.alive:
            self.damage(v, dmg, team)
        u = src
        if u is None:
            return
        s = u.s
        if s.get("chain"):  # E-Wiz: second nearest target + stun on both (instant, no projectile)
            v.stun = max(v.stun, s.get("stun", 0))
            others = [w for w in self.units if w is not v and self.valid_target(u, w)
                      and math.hypot(w.x - u.x, w.y - u.y) <= s["range"] + w.radius]
            if others:
                w = min(others, key=lambda w: math.hypot(w.x - u.x, w.y - u.y))
                self.damage(w, dmg, u.team)
                w.stun = max(w.stun, s.get("stun", 0))

    def push(self, u, dx, dy):
        """Displace a unit (knockback / recoil); ground units can't be pushed into blocked tiles."""
        if u.building or u.tower:
            return
        nx, ny = u.x + dx, u.y + dy
        if u.flying or not pathing.blocked(nx, ny):
            u.x, u.y = nx, ny
        elif not pathing.blocked(nx, u.y):
            u.x = nx
        elif not pathing.blocked(u.x, ny):
            u.y = ny

    def step_sparks(self, dt):
        """Firecracker shrapnel: piercing sparks, each damages every enemy it passes once."""
        for p in list(self.sparks):
            step = min(p["left"], p["speed"] * dt)
            p["x"] += p["dx"] * step; p["y"] += p["dy"] * step; p["left"] -= step
            for v in self.units:
                if v.alive and v.team != p["team"] and v.id not in p["hit"] and \
                        math.hypot(v.x - p["x"], v.y - p["y"]) <= p["radius"] + v.radius:
                    p["hit"].add(v.id)
                    self._src = p.get("play")
                    self.damage(v, p["dmg"] * (1.0 if not v.tower else 1.0), p["team"])
            self._src = None
            if p["left"] <= 1e-9:
                self.sparks.remove(p)

    def burst(self, p):
        sh = p["shrapnel"]
        ang = math.atan2(p["ty"] - p["oy"], p["tx"] - p["ox"])
        for k in range(sh["n"]):
            a = ang + math.radians(-sh["fan_deg"] / 2 + k * sh["fan_deg"] / max(1, sh["n"] - 1))
            self.sparks.append(dict(team=p["team"], x=p["tx"], y=p["ty"], dx=math.cos(a), dy=math.sin(a),
                                    left=sh["range"], speed=sh["speed"], radius=sh["radius"], dmg=sh["damage"],
                                    hit=set(), play=p.get("play")))

    def step_projectiles(self, dt):
        self.step_sparks(dt)
        for p in list(self.projectiles):
            v = p["target"]
            if p["homing"] and v.alive:
                p["tx"], p["ty"] = v.x, v.y
            dx, dy = p["tx"] - p["x"], p["ty"] - p["y"]
            d = math.hypot(dx, dy)
            step = p["speed"] * dt
            if d <= step + (v.radius if v.alive and p["homing"] else 0.0):
                self.projectiles.remove(p)
                self._src = p.get("play")
                if p.get("shrapnel"):
                    self.burst(p)
                elif p["splash"] > 0 or p["kamikaze"]:
                    self.hit(p["team"], v, p["dmg"], p["splash"], p["hits_air"], p["ground"],
                             kamikaze=p["kamikaze"], freeze=p["freeze"], at=(p["tx"], p["ty"]))
                elif v.alive and (p["homing"] or math.hypot(v.x - p["tx"], v.y - p["ty"]) <= v.radius + 0.3):
                    self.damage(v, p["dmg"], p["team"])
                self._src = None
            else:
                p["x"] += dx / d * step; p["y"] += dy / d * step

    # ---- main loop --------------------------------------------------------
    def step(self, dt=DT):
        if self.done:
            return
        self.t += dt
        for k in range(2):
            self.elixir[k] = min(10.0, self.elixir[k] + ELIXIR_RATE * self.elixir_mult() * dt)
        for sp in list(self.pending_spells):
            if self.t >= sp["t"]:
                self.cast(sp)
        self.step_projectiles(dt)
        for u in list(self.units):
            if not u.alive:
                continue
            if u.deploy > 0:
                u.deploy -= dt
                continue
            u.stun = max(0.0, u.stun - dt)
            u.slow = max(0.0, u.slow - dt)
            s = u.s
            if s["lifetime"] > 0:
                u.hp -= u.max_hp / s["lifetime"] * dt
                if u.hp <= 0:
                    self.kill(u, None)  # lifetime expired: nobody traded for it
                    continue
            if s.get("spawn") and s["spawn_n"]:
                u.spawn_t -= dt
                if u.spawn_t <= 0:
                    for k in range(s["spawn_n"]):
                        a = 2 * math.pi * k / s["spawn_n"]
                        self.spawn(s["spawn"], u.team, u.x + 0.7 * math.cos(a), u.y + 0.7 * math.sin(a), deploy=0.5,
                                   play_id=u.play_id)
                    u.spawn_t = s["spawn_every"]
            if u.stun > 0 or (u.tower == "king" and not u.active):
                continue
            # Targeting (user, 2026-12-02): while ATTACKING (target valid and in range) a unit keeps its target until
            # it dies or leaves range; while WALKING it keeps scanning and switches to the nearest valid target in
            # sight (e.g. a Firecracker walking to the tower after a golem died turns onto the Golemites).
            tv = u.target
            attacking = tv is not None and self.valid_target(u, tv) and (
                math.hypot(tv.x - u.x, tv.y - u.y) - tv.radius - u.radius <= s["range"])
            if not attacking:  # buildings / towers too: a target that left range is dropped (acquire finds the next)
                new = self.acquire(u)
                if new is not u.target:
                    u.inferno_t = 0.0
                    if not u.loaded:  # first attack on a new target = hit speed - load time
                        u.cooldown = max(u.cooldown, s["first_attack"])
                u.target = new
            v = u.target
            if v is None:
                continue
            d = math.hypot(v.x - u.x, v.y - u.y) - v.radius - u.radius
            if d <= s["range"] and self.valid_target(u, v):
                if u.charging:
                    u.cooldown = 0.0     # charged hit lands instantly (wiki first-attack table)
                else:
                    u.charge_dist = 0.0  # locked in an attack before the charge started
                u.cooldown -= dt
                u.inferno_t += dt
                if u.cooldown <= 0:
                    self._src = u.play_id
                    self.attack(u, v)
                    self._src = None
                    u.cooldown = s["hit_speed"]
            elif not u.building:
                if not u.loaded:
                    u.cooldown = s["first_attack"]  # walking: next first attack = hit speed - load time
                x0, y0 = u.x, u.y
                pathing.step(u, (v.x, v.y), dt, self)
                if s.get("charge_range"):
                    u.charge_dist += math.hypot(u.x - x0, u.y - y0)
                    if u.charge_dist >= s["charge_range"]:
                        u.charging = True
        pathing.separate([u for u in self.units if u.alive], self)
        self.units = [u for u in self.units if u.alive or u.tower]
        self.check_end()

    def cast(self, sp):
        self._src = sp.get("play")
        try:
            self._cast(sp)
        finally:
            self._src = None

    def _cast(self, sp):
        c = CARDS[sp["card"]]
        if sp["card"] == "Earthquake":  # damage per second for `duration`
            if self.t >= sp["t"] + sp["ticks"]:
                self.area_damage(sp["team"], sp["x"], sp["y"], c["radius"], c["damage"] / c["duration"], ground=True,
                                 hits_air=False, tower_pct=c["tower_pct"], building_mult=c["building_mult"])
                sp["ticks"] += 1
            if sp["ticks"] >= c["duration"]:
                self.pending_spells.remove(sp)
            return
        tp = c.get("tower_pct", 1.0)
        hit = [v for v in self.units if v.alive and v.team != sp["team"]
               and math.hypot(v.x - sp["x"], v.y - sp["y"]) <= c["radius"] + v.radius]
        if sp["card"] == "Zap":
            tp = c["tower_damage"] / c["damage"]
            for v in hit:  # Zap is the only thing that cancels a Dark Prince charge
                v.charging, v.charge_dist = False, 0.0
        self.area_damage(sp["team"], sp["x"], sp["y"], c["radius"], c["damage"], stun=c.get("stun", 0), tower_pct=tp)
        if c.get("pushback"):  # Fireball knockback, away from the impact point
            for v in hit:
                if v.alive and not v.s.get("ignore_pushback"):
                    dx, dy = v.x - sp["x"], v.y - sp["y"]
                    n = math.hypot(dx, dy) or 1.0
                    self.push(v, dx / n * c["pushback"], dy / n * c["pushback"])
        self.pending_spells.remove(sp)

    def check_end(self):
        c0, c1 = self.crowns(0), self.crowns(1)
        if c0 == 3 or c1 == 3:
            self.done, self.winner = True, 0 if c0 == 3 else 1
        elif self.t >= REGULATION and c0 != c1:
            self.done, self.winner = True, 0 if c0 > c1 else 1
        elif self.t >= REGULATION + OVERTIME:
            self.done = True
            h0 = sum(t.hp for (tm, _), t in self.towers.items() if tm == 0 and t.alive)
            h1 = sum(t.hp for (tm, _), t in self.towers.items() if tm == 1 and t.alive)
            self.winner = None if abs(h0 - h1) < 1 else (0 if h0 > h1 else 1)  # tiebreak: lowest tower HP loses
