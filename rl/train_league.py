"""Cut-down AlphaStar-style league (2026-12-02): an exploiter for the ENEMY deck finds the holes in our agent,
then our agent is fine-tuned against a pool of scripted bots + exploiter snapshots (PFSP-weighted).

    python rl/train_league.py bc      --team 1 --out rl_runs/bc_enemy            # imitation start (CounterBot demos)
    python rl/train_league.py train   --team 1 --init rl_runs/bc_enemy/model.zip \
                                   --pool '[{"kind":"model","path":"rl_runs/ppo_bc/model.zip","name":"ppo_bc"}]' \
                                   --out rl_runs/exploiter --snap-every 2000000             # exploiter
    python rl/train_league.py train   --team 0 --init rl_runs/ppo_bc/model.zip --pool rl_runs/main_pool.json \
                                   --pfsp --out rl_runs/main_league                         # main agent
    python rl/train_league.py matrix  --ours a.zip,b.zip,trainer,counter --enemy x.zip,trainer,counter --games 100
                                   -> win matrix + Elo (league_eval.json / .png)

Pool entries: {"kind": "trainer"|"counter"|"model", "path": ..., "name": ..., "weight": w, "fixed": true}.
--pfsp: every --pfsp-every steps, re-weight the non-fixed entries by (1 - win rate)^2 against them ("hard"
PFSP, AlphaStar), keeping the fixed entries' (scripted bots') weights as given.
"""
import argparse
import json
import sys
import time
import multiprocessing as mp


def Pool(n):
    # spawn, not fork: forking after torch has started threads segfaulted on Linux (2026-12-02 run)
    return mp.get_context("spawn").Pool(n)
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "vision"), str(ROOT / "tracking"), str(ROOT / "rl")]  # run from anywhere

GAMMA = 0.995


def spec_of(s):
    if s in ("trainer", "counter"):
        return {"kind": s, "name": s}
    return {"kind": "model", "path": s, "name": Path(s).parent.name + ("/" + Path(s).stem if "snap" in s else "")}


# ---------------------------------------------------------------- imitation start for either deck
def _demo(args):
    seed, team = args
    from sim.bot import CounterBot
    from sim.league import LeagueEnv
    from sim.obs import encode
    env = LeagueEnv(learner_team=team, pool=[{"kind": "trainer"}], seed=seed, k_trade=0.02, k_leak=0.002)
    obs, _ = env.reset(seed=seed)
    bot = CounterBot(team=team, seed=seed + 7)
    O, M, A, R = [], [], [], []
    done, info = False, {}
    while not done:
        g = env.game
        mask = env.action_masks()
        rec = []
        real = g.play
        g.play = lambda t, slot, col, row: rec.append((slot, col, row)) or True
        try:
            bot.act(g)
        finally:
            g.play = real
        a = 0
        if rec:
            slot, col, row = rec[0]
            a = encode(slot, col, row if team == 0 else 31 - row)
        if not mask[a]:
            a = 0
        O.append(obs); M.append(mask); A.append(a)
        obs, r, done, _, info = env.step(a)
        R.append(r)
    ret, G = np.zeros(len(R), np.float32), 0.0
    for i in range(len(R) - 1, -1, -1):
        G = R[i] + GAMMA * G
        ret[i] = G
    return dict(won=info.get("winner") == team, obs=np.array(O, np.float32), mask=np.array(M, bool),
                act=np.array(A, np.int64), ret=ret)


def new_model(env, a):
    from sb3_contrib import MaskablePPO
    return MaskablePPO("MlpPolicy", env, n_steps=a.n_steps, batch_size=a.batch, n_epochs=4, gamma=GAMMA,
                       gae_lambda=0.95, learning_rate=a.lr, ent_coef=a.ent, clip_range=0.2,
                       policy_kwargs=dict(net_arch=[256, 256]), verbose=0, device="cpu")


def bc(a):
    import torch
    from stable_baselines3.common.vec_env import DummyVecEnv
    from sim.league import LeagueEnv
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    with Pool(a.procs) as pool:
        demos = pool.map(_demo, [(s, a.team) for s in range(60000, 60000 + a.games)], chunksize=4)
    won = [d for d in demos if d["won"]]
    obs = np.concatenate([d["obs"] for d in won]); mask = np.concatenate([d["mask"] for d in won])
    act = np.concatenate([d["act"] for d in won]); ret = np.concatenate([d["ret"] for d in won])
    print(f"demos: {len(won)}/{len(demos)} won by CounterBot as team {a.team}; {len(act)} samples, "
          f"{int((act > 0).sum())} plays; {time.time() - t0:.0f} s", flush=True)
    env = DummyVecEnv([lambda: LeagueEnv(learner_team=a.team, seed=0)])
    model = new_model(env, a)
    pol = model.policy
    opt = torch.optim.Adam(pol.parameters(), lr=1e-3)
    O, A, Rt = torch.as_tensor(obs), torch.as_tensor(act), torch.as_tensor(ret)
    W = torch.where(A > 0, torch.tensor(3.0), torch.tensor(1.0))
    for ep in range(a.epochs):
        perm = torch.randperm(len(A)); tot = acc = 0.0
        for i in range(0, len(A), 1024):
            idx = perm[i:i + 1024]
            dist = pol.get_distribution(O[idx], action_masks=mask[idx.numpy()])
            v = pol.predict_values(O[idx]).squeeze(-1)
            loss = -(W[idx] * dist.log_prob(A[idx])).sum() / W[idx].sum() + 0.5 * torch.mean((v - Rt[idx]) ** 2)
            opt.zero_grad(); loss.backward(); opt.step()
            with torch.no_grad():
                acc += (dist.distribution.probs.argmax(-1) == A[idx]).float().sum().item(); tot += loss.item() * len(idx)
        print(f"epoch {ep + 1}: loss {tot / len(A):.3f}  action acc {acc / len(A):.3f}", flush=True)
    model.save(out / "model")
    res = evaluate(model, a.team, [{"kind": "trainer", "name": "trainer"}, {"kind": "counter", "name": "counter"}], 100)
    (out / "bc.json").write_text(json.dumps(res, indent=1))
    print("BC eval:", res)


# ---------------------------------------------------------------- evaluation
def _eval_games(args):
    model_path, team, spec, seeds = args
    from sim.league import LeagueEnv, _load
    m = _load(model_path)
    env = LeagueEnv(learner_team=team, pool=[spec], seed=seeds[0])
    w = l = 0
    for s in seeds:
        obs, _ = env.reset(seed=s)
        done = False
        while not done:
            act, _ = m.predict(obs, action_masks=env.action_masks(), deterministic=True)
            obs, _, done, _, info = env.step(int(act))
        w += info["winner"] == team; l += info["winner"] == 1 - team
    return w, l, len(seeds)


def evaluate(model, team, specs, n, procs=8, tmp=None):
    """Win rate of `model` (an object or a path) playing `team` vs each spec; deterministic policy."""
    path = model if isinstance(model, str) else None
    if path is None:
        tmp = tmp or Path("/tmp/league_eval_model")
        model.save(tmp); path = str(tmp) + ".zip"
        from sim import league
        league._MODELS.pop(path, None)
    jobs, keys = [], []
    for sp in specs:
        seeds = list(range(777000, 777000 + n))
        for k in range(procs):
            if seeds[k::procs]:
                jobs.append((path, team, sp, seeds[k::procs])); keys.append(sp.get("name", sp["kind"]))
    with Pool(procs) as pool:
        res = pool.map(_eval_games, jobs)
    out = {}
    for k, (w, l, n_) in zip(keys, res):
        o = out.setdefault(k, [0, 0, 0]); o[0] += w; o[1] += l; o[2] += n_
    return {k: dict(win=w / n_, loss=l / n_, n=n_) for k, (w, l, n_) in out.items()}


# ---------------------------------------------------------------- training (exploiter or main)
def train(a):
    from sb3_contrib import MaskablePPO
    from stable_baselines3.common.callbacks import BaseCallback
    from stable_baselines3.common.vec_env import SubprocVecEnv, VecMonitor
    from sim.league import LeagueEnv
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    pool_file = out / "pool.json"
    pool = json.loads(Path(a.pool).read_text()) if Path(a.pool).exists() else json.loads(a.pool)
    pool_file.write_text(json.dumps(pool, indent=1))
    eval_specs = [dict(p, weight=1.0) for p in pool] if not a.eval else [spec_of(s) for s in a.eval.split(",")]

    def mk(i):
        return lambda: LeagueEnv(learner_team=a.team, pool=str(pool_file), seed=2000 + i, k_trade=a.k_trade,
                                 k_leak=a.k_leak)
    venv = VecMonitor(SubprocVecEnv([mk(i) for i in range(a.envs)], start_method="spawn"))
    if a.init:
        model = MaskablePPO.load(a.init, env=venv, device="cpu",
                                 custom_objects=dict(learning_rate=a.lr, ent_coef=a.ent, lr_schedule=lambda _: a.lr,
                                                     n_steps=a.n_steps, batch_size=a.batch, clip_range=0.2,
                                                     clip_range_vf=None))
        # every pickled callable is replaced: a schedule pickled on the Mac (Python 3.14) segfaults when called
        # under the pod's Python 3.12 (2026-12-02: crash at the first PPO update when starting from ppo_bc)
        from stable_baselines3.common.utils import ConstantSchedule
        model.learning_rate, model.ent_coef = a.lr, a.ent
        model.clip_range = ConstantSchedule(0.2)
        model._setup_lr_schedule()
    else:
        model = new_model(venv, a)
    log = []

    def reweight(m):
        res = evaluate(m, a.team, [p for p in pool if not p.get("fixed")], a.pfsp_games, a.procs, tmp=out / "_eval")
        for p in pool:
            if not p.get("fixed"):
                wr = res[p.get("name", p["kind"])]["win"]
                p["weight"] = round(a.pfsp_share * max(0.02, (1 - wr) ** 2), 4)
        hard = [p for p in pool if not p.get("fixed")]
        tot = sum(p["weight"] for p in hard)
        for p in hard:  # non-fixed entries share pfsp_share of the sampling mass
            p["weight"] = round(a.pfsp_share * p["weight"] / tot, 4)
        pool_file.write_text(json.dumps(pool, indent=1))
        return {p.get("name"): p["weight"] for p in pool}

    class CB(BaseCallback):
        def __init__(self):
            super().__init__(); self.t0 = time.time(); self.next_eval = 0; self.next_snap = a.snap_every
            self.next_pfsp = a.pfsp_every

        def _on_step(self):
            n = self.num_timesteps
            if a.pfsp and n >= self.next_pfsp:
                self.next_pfsp += a.pfsp_every
                print("PFSP weights:", reweight(self.model), flush=True)
            if a.snap_every and n >= self.next_snap:
                self.next_snap += a.snap_every
                self.model.save(out / f"snap_{n // 1_000_000:03d}M")
            if n >= self.next_eval:
                self.next_eval += a.eval_every
                res = evaluate(self.model, a.team, eval_specs, a.eval_games, a.procs, tmp=out / "_eval")
                log.append(dict(steps=n, wall=round(time.time() - self.t0), **{k: v["win"] for k, v in res.items()}))
                (out / "winrate.json").write_text(json.dumps(log, indent=1))
                self.model.save(out / "model")
                print(f"{n:>10d} steps ({log[-1]['wall']} s)  " + "  ".join(f"{k} {v['win']:.2f}" for k, v in res.items()),
                      flush=True)
            return True

    if a.pfsp:
        print("PFSP weights (start):", reweight(model), flush=True)
    model.learn(a.steps, callback=CB(), reset_num_timesteps=True)
    model.save(out / "model")
    res = evaluate(model, a.team, eval_specs, 100, a.procs, tmp=out / "_eval")
    log.append(dict(steps=a.steps, final=True, **{k: v["win"] for k, v in res.items()}))
    (out / "winrate.json").write_text(json.dumps(log, indent=1))
    print("final (100 games/opponent):", {k: v["win"] for k, v in res.items()}, flush=True)


# ---------------------------------------------------------------- win matrix + Elo
def _match_batch(args):
    s0, s1, seeds = args
    from sim.league import play_match
    r = [play_match(s0, s1, s) for s in seeds]
    return sum(x == 0 for x in r), sum(x == 1 for x in r), len(seeds)


def matrix(a):
    ours = [spec_of(s) for s in a.ours.split(",")]
    enemy = [spec_of(s) for s in a.enemy.split(",")]
    for sp in ours + enemy:  # policies play stochastically as opponents; deterministic here for evaluation
        sp["deterministic"] = True
    jobs, keys = [], []
    for i, s0 in enumerate(ours):
        for j, s1 in enumerate(enemy):
            seeds = list(range(888000, 888000 + a.games))
            for k in range(a.procs):
                jobs.append((s0, s1, seeds[k::a.procs])); keys.append((i, j))
    with Pool(a.procs) as pool:
        res = pool.map(_match_batch, jobs)
    W = np.zeros((len(ours), len(enemy))); L = np.zeros_like(W); N = np.zeros_like(W)
    for (i, j), (w, l, n) in zip(keys, res):
        W[i, j] += w; L[i, j] += l; N[i, j] += n
    # Elo: logistic fit on all games (draws = half), one rating per player, mean 1500
    names = [s["name"] + " (ours)" for s in ours] + [s["name"] + " (enemy)" for s in enemy]
    r = np.zeros(len(names))
    for _ in range(3000):
        g = np.zeros_like(r)
        for i in range(len(ours)):
            for j in range(len(enemy)):
                p = 1 / (1 + 10 ** ((r[len(ours) + j] - r[i]) / 400))
                score = (W[i, j] + 0.5 * (N[i, j] - W[i, j] - L[i, j]))
                g[i] += score - N[i, j] * p; g[len(ours) + j] -= score - N[i, j] * p
        r += 2.0 * g / max(1, a.games); r -= r.mean()
    elo = {n: round(1500 + x) for n, x in zip(names, r)}
    out = dict(ours=[s["name"] for s in ours], enemy=[s["name"] for s in enemy], win=(W / N).round(3).tolist(),
               loss=(L / N).round(3).tolist(), games=int(a.games), elo=elo)
    Path(a.out).write_text(json.dumps(out, indent=1))
    print("win rate of row (our deck) vs column (enemy deck):")
    print(" " * 26 + "".join(f"{s['name'][:14]:>15s}" for s in enemy))
    for i, s in enumerate(ours):
        print(f"{s['name'][:25]:26s}" + "".join(f"{W[i, j] / N[i, j]:15.2f}" for j in range(len(enemy))))
    print("Elo:", json.dumps(dict(sorted(elo.items(), key=lambda kv: -kv[1])), indent=1))


def main():
    p = argparse.ArgumentParser()
    p.add_argument("cmd", choices=["bc", "train", "matrix"])
    p.add_argument("--team", type=int, default=0)
    p.add_argument("--out", default="rl_runs/league")
    p.add_argument("--procs", type=int, default=8)
    p.add_argument("--games", type=int, default=400)
    p.add_argument("--epochs", type=int, default=10)
    p.add_argument("--init", default="")
    p.add_argument("--pool", default='[{"kind": "trainer"}]')
    p.add_argument("--eval", default="", help="comma list of opponents to report (default: the pool)")
    p.add_argument("--steps", type=int, default=10_000_000)
    p.add_argument("--envs", type=int, default=8)
    p.add_argument("--n-steps", type=int, default=1024)
    p.add_argument("--batch", type=int, default=1024)
    p.add_argument("--lr", type=float, default=3e-4)
    p.add_argument("--ent", type=float, default=0.01)
    p.add_argument("--k-trade", type=float, default=0.0)
    p.add_argument("--k-leak", type=float, default=0.0)
    p.add_argument("--eval-every", type=int, default=1_000_000)
    p.add_argument("--eval-games", type=int, default=40)
    p.add_argument("--snap-every", type=int, default=0)
    p.add_argument("--pfsp", action="store_true")
    p.add_argument("--pfsp-every", type=int, default=2_000_000)
    p.add_argument("--pfsp-games", type=int, default=40)
    p.add_argument("--pfsp-share", type=float, default=0.7)
    p.add_argument("--ours", default="")
    p.add_argument("--enemy", default="")
    a = p.parse_args()
    {"bc": bc, "train": train, "matrix": matrix}[a.cmd](a)


if __name__ == "__main__":
    main()
