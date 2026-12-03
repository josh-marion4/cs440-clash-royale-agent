"""Imitation warm start (behaviour cloning) for the RL agent.

    python rl/train_bc.py [--games 400] [--epochs 10] [--out rl_runs/bc]

1. Demonstrations: the scripted TrainerBot plays OUR deck (team 0) against TrainerBot (team 1),
   stepped exactly like CREnv (0.5 s decisions, detection noise on). At every decision the bot's
   choice is recorded as the agent's action index (sim/obs.encode; 0 = wait) together with the
   observation and mask the agent would see. Only won games are kept.
2. Pre-training: the same MaskablePPO policy as train_rl.py learns those actions (masked
   cross-entropy, play actions weighted x3 vs waits) and the value head learns discounted returns.
3. Evaluation vs TrainerBot (100 games, as in train_rl.evaluate) -> rl_runs/bc/bc.json.
Fine-tune afterwards:  python rl/train_rl.py --noise --init rl_runs/bc/model.zip --out rl_runs/ppo_bc
"""
import argparse
import json
import sys
import time
from multiprocessing import Pool
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "vision"), str(ROOT / "tracking"), str(ROOT / "rl")]  # run from anywhere
NOISE = {"p_drop": 0.05, "sigma": 0.3, "p_swap": 0.02}
GAMMA = 0.995


def play_demo(seed):
    from sim.bot import TrainerBot
    from sim.env import CREnv
    from sim.obs import encode
    env = CREnv(noise=NOISE, seed=seed)
    obs, _ = env.reset(seed=seed)
    bot = TrainerBot(team=0, seed=seed + 7)
    O, M, A, R = [], [], [], []
    done, info = False, {}
    while not done:
        g = env.game
        mask = env.action_masks()
        rec = []
        real_play = g.play
        g.play = lambda team, slot, col, row: rec.append((slot, col, row)) or True  # record, don't execute
        try:
            bot.act(g)
        finally:
            g.play = real_play
        a = encode(*rec[0]) if rec else 0
        if not mask[a]:
            a = 0
        O.append(obs); M.append(mask); A.append(a)
        obs, r, done, _, info = env.step(a)
        R.append(r)
    ret, G = np.zeros(len(R), np.float32), 0.0
    for i in range(len(R) - 1, -1, -1):
        G = R[i] + GAMMA * G
        ret[i] = G
    return dict(won=info.get("winner") == 0, obs=np.array(O, np.float32), mask=np.array(M, bool),
                act=np.array(A, np.int64), ret=ret)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--games", type=int, default=400)
    p.add_argument("--epochs", type=int, default=10)
    p.add_argument("--batch", type=int, default=1024)
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--play-weight", type=float, default=3.0)
    p.add_argument("--out", default="rl_runs/bc")
    p.add_argument("--procs", type=int, default=8)
    a = p.parse_args()
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    with Pool(a.procs) as pool:
        demos = pool.map(play_demo, range(50000, 50000 + a.games), chunksize=4)
    won = [d for d in demos if d["won"]]
    obs = np.concatenate([d["obs"] for d in won]); mask = np.concatenate([d["mask"] for d in won])
    act = np.concatenate([d["act"] for d in won]); ret = np.concatenate([d["ret"] for d in won])
    n_play = int((act > 0).sum())
    print(f"demos: {len(won)}/{len(demos)} games won by the bot ({len(won) / len(demos):.0%}); "
          f"{len(act)} samples, {n_play} plays ({n_play / len(act):.1%}); {time.time() - t0:.0f} s", flush=True)

    import torch
    from sb3_contrib import MaskablePPO
    from train_rl import evaluate, make_env
    from stable_baselines3.common.vec_env import DummyVecEnv
    env = DummyVecEnv([make_env(0, True)])
    model = MaskablePPO("MlpPolicy", env, n_steps=1024, batch_size=1024, n_epochs=4, gamma=GAMMA, gae_lambda=0.95,
                        learning_rate=3e-4, ent_coef=0.01, policy_kwargs=dict(net_arch=[256, 256]), verbose=0,
                        device="cpu")
    pol = model.policy
    opt = torch.optim.Adam(pol.parameters(), lr=a.lr)
    O = torch.as_tensor(obs); A = torch.as_tensor(act); Rt = torch.as_tensor(ret)
    W = torch.where(A > 0, torch.tensor(a.play_weight), torch.tensor(1.0))
    n = len(A)
    hist = []
    for ep in range(a.epochs):
        perm = torch.randperm(n)
        tot = acc = accp = np_ = massp = 0.0
        for i in range(0, n, a.batch):
            idx = perm[i:i + a.batch]
            dist = pol.get_distribution(O[idx], action_masks=mask[idx.numpy()])
            logp = dist.log_prob(A[idx])
            v = pol.predict_values(O[idx]).squeeze(-1)
            loss = -(W[idx] * logp).sum() / W[idx].sum() + 0.5 * torch.mean((v - Rt[idx]) ** 2)
            opt.zero_grad(); loss.backward(); opt.step()
            with torch.no_grad():
                pred = dist.distribution.probs.argmax(-1)
                ok = (pred == A[idx]).float()
                acc += ok.sum().item(); tot += loss.item() * len(idx)
                pm = A[idx] > 0
                accp += ok[pm].sum().item(); np_ += pm.sum().item()
                pmass = (1 - dist.distribution.probs[:, 0])[pm].sum().item()
                massp += pmass
        hist.append(dict(epoch=ep + 1, loss=tot / n, acc=acc / n, play_acc=accp / max(1, np_),
                         play_mass=massp / max(1, np_)))
        print(f"epoch {ep + 1}: loss {tot / n:.3f}  action acc {acc / n:.3f}  play-action acc {accp / max(1, np_):.3f}"
              f"  P(play | bot played) {massp / max(1, np_):.2f}", flush=True)
        massp = 0.0
    model.save(out / "model")
    w, l, d = evaluate(model, 100, True)
    res = dict(demo_games=len(demos), demo_won=len(won), samples=int(n), plays=n_play, epochs=hist,
               eval=dict(win=w, loss=l, draw=d))
    (out / "bc.json").write_text(json.dumps(res, indent=1))
    print(f"BC policy vs TrainerBot (100 games): win {w:.2f} loss {l:.2f} draw {d:.2f}")


if __name__ == "__main__":
    main()
