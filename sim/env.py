"""Gymnasium env: we play our deck (team 0) against a scripted opponent (step 8).
Observation and mask come from sim/obs.py (shared with train_bc.py and live/agent.py).

Observation (matches what vision can provide):
  units  : up to MAX_UNITS rows of [present, team(+1 us / -1 enemy), class one-hot (17 detector
           classes), x/18, y/32, hp fraction]; nearest-to-our-king first
  towers : 6 HP fractions (ours L/R/K, enemy L/R/K)
  elixir/10, time/240, overtime flag
  hand   : 4 slots one-hot over our 8 cards, + next card one-hot
noise (optional, detection-like): drop units with p_drop, jitter positions by sigma tiles,
  swap class with p_swap, hp fraction quantised to 0.1.

Action: Discrete(1 + 4*32*18): 0 = wait, else slot*576 + row*18 + col (centre tile).
action_masks(): wait always legal; card actions legal if affordable and the tile is placeable
  for that card (arena_map.placeable_grid via Game.placeable).
One step = DECISION_DT seconds of game time.
Reward: +-1 at the end (win/loss, 0 draw), +0.3 per crown change, +0.1 x net tower-HP-fraction
  change per step, + k_trade x net elixir trade per step (elixir value of enemy units we destroyed
  minus ours they destroyed; a unit is worth its card cost / units deployed, later spawns 0;
  default 0.02/elixir: killing a Giant = +0.1), - k_leak x seconds spent at 10 elixir
  (default 0.002/s). k_trade = k_leak = 0 gives the original reward (ppo_bc was trained on it).
  + k_play x net per-play credit per step (2026-12-02, replaces k_trade by default): sum over our plays of damage
  dealt (damage share of enemy unit value) + damage absorbed (K_ABSORB x share of own value soaked), minus the
  same for the enemy's plays (sim/engine.Game.plays / credit).
"""
import random

import gymnasium as gym
import numpy as np

from sim.bot import CounterBot, RandomBot, TrainerBot
from sim.engine import DT, Game

from sim.obs import (CARD_IDX, CLASSES, CLS_IDX, MAX_UNITS, N_ACTIONS, N_TILES, OBS_DIM, OUR,  # noqa: F401
                     TOWER_ORDER, UNIT_F, build_obs, legal_mask, view_from_game)

DECISION_DT = 0.5


class CREnv(gym.Env):
    metadata = {"render_modes": []}

    def __init__(self, opponent="trainer", noise=None, seed=None, k_trade=0.0, k_leak=0.002, k_play=0.02):
        super().__init__()
        self.k_trade, self.k_leak, self.k_play = k_trade, k_leak, k_play
        self.opponent_kind, self.noise = opponent, noise or {}
        self.rng = random.Random(seed)
        self.observation_space = gym.spaces.Box(-1.0, 1.0, (OBS_DIM,), np.float32)
        self.action_space = gym.spaces.Discrete(N_ACTIONS)
        self.game = None

    # --- gym API ---------------------------------------------------------
    def reset(self, seed=None, options=None):
        super().reset(seed=seed)
        if seed is not None:
            self.rng.seed(seed)
        s = self.rng.randrange(1 << 30)
        self.game = Game(seed=s)
        self.opp = {"counter": CounterBot, "random": RandomBot}.get(self.opponent_kind, TrainerBot)(team=1, seed=s + 1)
        self.prev = self._tower_state()
        self.prev_trade = list(self.game.trade)
        self.prev_credit = list(self.game.credit)
        return self._obs(), {}

    def step(self, action):
        g = self.game
        illegal = False
        if action:
            slot, rest = divmod(action - 1, N_TILES)
            row, col = divmod(rest, 18)
            illegal = not g.play(0, slot, col, row)
        leak = 0.0
        for _ in range(int(round(DECISION_DT / DT))):
            self.opp.act(g)
            if g.elixir[0] >= 10.0:
                leak += DT
            g.step()
            if g.done:
                break
        cur = self._tower_state()
        r = 0.1 * ((self.prev[1] - cur[1]) - (self.prev[0] - cur[0]))
        r += 0.3 * ((cur[2] - self.prev[2]) - (cur[3] - self.prev[3]))
        if illegal:
            r -= 0.05
        tr = (g.trade[0] - self.prev_trade[0]) - (g.trade[1] - self.prev_trade[1])
        r += self.k_trade * tr - self.k_leak * leak
        cr = (g.credit[0] - self.prev_credit[0]) - (g.credit[1] - self.prev_credit[1])
        r += self.k_play * cr
        self.prev_trade, self.prev_credit = list(g.trade), list(g.credit)
        self.prev = cur
        if g.done:
            r += 1.0 if g.winner == 0 else (-1.0 if g.winner == 1 else 0.0)
        return self._obs(), float(r), g.done, False, {"winner": g.winner, "illegal": illegal, "trade": tr, "leak": leak}

    def action_masks(self):
        g = self.game
        return legal_mask(g.hand(0), g.elixir[0], g.towers_down(0))

    # --- helpers -----------------------------------------------------------
    def _tower_state(self):
        g = self.game
        own = sum(max(0, g.towers[k].hp) / g.towers[k].max_hp for k in TOWER_ORDER[:3]) / 3
        opp = sum(max(0, g.towers[k].hp) / g.towers[k].max_hp for k in TOWER_ORDER[3:]) / 3
        return own, opp, g.crowns(0), g.crowns(1)

    def _obs(self):
        return build_obs(view_from_game(self.game), self.noise, self.rng)
