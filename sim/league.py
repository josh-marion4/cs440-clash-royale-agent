"""League self-play pieces (cut-down AlphaStar-style league, 2026-12-02).

Two decks, two networks: an agent for OUR deck (team 0) and one for the ENEMY deck (team 1). Both use the
same observation/action layout (sim/obs.py); team 1 sees a mirrored board (rows flipped) so it also plays
"from the bottom", and its hand slots are one-hot over its own deck.

  PolicyBot(model_path, team)     a frozen MaskablePPO network driving one side (sampled actions)
  LeagueEnv(learner_team, pool)   Gymnasium env: the learner plays `learner_team`; at every reset the opponent
                                  is drawn from a pool file (JSON list of {"kind": "trainer"|"counter"|"model",
                                  "path": ..., "weight": w}); the file is re-read when it changes, so the league
                                  driver can add snapshots / re-weight (PFSP) between rounds.
Reward is CREnv's, from the learner's side.
"""
import json
import os
import random

import gymnasium as gym
import numpy as np

from sim.bot import CounterBot, TrainerBot
from sim.engine import DT, Game
from sim.obs import N_ACTIONS, N_TILES, OBS_DIM, build_obs, legal_mask, mirror_row, view_from_game

DECISION_DT = 0.5
NOISE = {"p_drop": 0.05, "sigma": 0.3, "p_swap": 0.02}

_MODELS = {}


def _load(path):
    if path not in _MODELS:
        import torch
        torch.set_num_threads(1)  # one env per process: keep inference single-threaded
        from sb3_contrib import MaskablePPO
        _MODELS[path] = MaskablePPO.load(path, device="cpu")
    return _MODELS[path]


def decode_for(action, team):
    """Policy action -> (slot, col, engine_row) for `team`, or None for wait."""
    if not action:
        return None
    slot, rest = divmod(int(action) - 1, N_TILES)
    row, col = divmod(rest, 18)
    return slot, col, mirror_row(row, team)


def mask_for(game, team):
    """Action mask in the policy's (mirrored) frame. Team 1's engine grid is flipud of team 0's for the same
    towers_down, so the mirrored mask is exactly the team-0 rule with team 1's own towers_down."""
    return legal_mask(game.hand(team), game.elixir[team], game.towers_down(team))


class PolicyBot:
    """A frozen network as an opponent: decides every DECISION_DT, like the learner."""

    def __init__(self, path, team, seed=None, noise=NOISE, deterministic=False):
        self.model, self.team = _load(path), team
        self.rng, self.noise, self.det = random.Random(seed), noise, deterministic
        self.next_t = 0.0

    def act(self, game):
        if game.t + 1e-9 < self.next_t:
            return
        self.next_t = game.t + DECISION_DT
        obs = build_obs(view_from_game(game, self.team), self.noise, self.rng)
        a, _ = self.model.predict(obs, action_masks=mask_for(game, self.team), deterministic=self.det)
        d = decode_for(int(a), self.team)
        if d:
            game.play(self.team, *d)


def make_opponent(spec, team, seed):
    k = spec["kind"]
    if k == "trainer":
        return TrainerBot(team=team, seed=seed)
    if k == "counter":
        return CounterBot(team=team, seed=seed)
    return PolicyBot(spec["path"], team, seed=seed, deterministic=spec.get("deterministic", False))


class LeagueEnv(gym.Env):
    metadata = {"render_modes": []}

    def __init__(self, learner_team=0, pool=None, noise=NOISE, seed=None, k_trade=0.0, k_leak=0.0, k_play=0.0):
        super().__init__()
        self.team, self.pool_src = learner_team, pool or [{"kind": "trainer", "weight": 1.0}]
        self.noise, self.k_trade, self.k_leak, self.k_play = noise or {}, k_trade, k_leak, k_play
        self.rng = random.Random(seed)
        self.observation_space = gym.spaces.Box(-1.0, 1.0, (OBS_DIM,), np.float32)
        self.action_space = gym.spaces.Discrete(N_ACTIONS)
        self._pool, self._mtime = None, None
        self.game, self.opp_spec = None, None

    def _read_pool(self):
        if not isinstance(self.pool_src, str):
            return self.pool_src
        m = os.path.getmtime(self.pool_src)
        if m != self._mtime:
            self._pool, self._mtime = json.loads(open(self.pool_src).read()), m
        return self._pool

    def reset(self, seed=None, options=None):
        super().reset(seed=seed)
        if seed is not None:
            self.rng.seed(seed)
        s = self.rng.randrange(1 << 30)
        self.game = Game(seed=s)
        pool = (options or {}).get("pool") or self._read_pool()
        self.opp_spec = self.rng.choices(pool, weights=[p.get("weight", 1.0) for p in pool])[0]
        self.opp = make_opponent(self.opp_spec, 1 - self.team, s + 1)
        self.prev = self._tower_state()
        self.prev_trade = list(self.game.trade)
        self.prev_credit = list(self.game.credit)
        return self._obs(), {}

    def step(self, action):
        g, me = self.game, self.team
        illegal = False
        d = decode_for(int(action), me)
        if d:
            illegal = not g.play(me, *d)
        leak = 0.0
        for _ in range(int(round(DECISION_DT / DT))):
            self.opp.act(g)
            if g.elixir[me] >= 10.0:
                leak += DT
            g.step()
            if g.done:
                break
        cur = self._tower_state()
        r = 0.1 * ((self.prev[1] - cur[1]) - (self.prev[0] - cur[0]))
        r += 0.3 * ((cur[2] - self.prev[2]) - (cur[3] - self.prev[3]))
        if illegal:
            r -= 0.05
        tr = (g.trade[me] - self.prev_trade[me]) - (g.trade[1 - me] - self.prev_trade[1 - me])
        r += self.k_trade * tr - self.k_leak * leak
        r += self.k_play * ((g.credit[me] - self.prev_credit[me]) - (g.credit[1 - me] - self.prev_credit[1 - me]))
        self.prev_trade, self.prev, self.prev_credit = list(g.trade), cur, list(g.credit)
        info = {"winner": g.winner, "illegal": illegal}
        if g.done:
            r += 1.0 if g.winner == me else (-1.0 if g.winner == 1 - me else 0.0)
            info["opp"] = self.opp_spec.get("name", self.opp_spec["kind"])
        return self._obs(), float(r), g.done, False, info

    def action_masks(self):
        return mask_for(self.game, self.team)

    def _tower_state(self):
        g, me = self.game, self.team
        own = sum(max(0, g.towers[(me, s)].hp) / g.towers[(me, s)].max_hp for s in ("left", "right", "king")) / 3
        opp = sum(max(0, g.towers[(1 - me, s)].hp) / g.towers[(1 - me, s)].max_hp for s in ("left", "right", "king")) / 3
        return own, opp, g.crowns(me), g.crowns(1 - me)

    def _obs(self):
        return build_obs(view_from_game(self.game, self.team), self.noise, self.rng)


def play_match(spec0, spec1, seed, max_t=None):
    """One game between two opponent specs (team 0 = our deck, team 1 = enemy deck). Returns winner (0/1/None)."""
    g = Game(seed=seed)
    a, b = make_opponent(spec0, 0, seed + 1), make_opponent(spec1, 1, seed + 2)
    while not g.done:
        a.act(g); b.act(g)
        g.step()
    return g.winner
