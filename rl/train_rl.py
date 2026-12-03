"""Step 8: train MaskablePPO on the simulator against the scripted TrainerBot.

    python rl/train_rl.py [--steps 5000000] [--envs 8] [--noise] [--out rl_runs/ppo1]

Every --eval-every steps it plays --eval-games games (deterministic policy, masked) vs the bot
and logs win rate to <out>/winrate.json; plot with: python rl/train_rl.py --plot <out>
"""
import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "vision"), str(ROOT / "tracking"), str(ROOT / "rl")]  # run from anywhere


NOISE = {"p_drop": 0.05, "sigma": 0.3, "p_swap": 0.02}
BRIDGE_TILES = {(3, 17), (14, 17)}  # where TrainerBot's (and the imitated policy's) bridge plays land


def make_env(rank, noise, k_trade=0.0, k_leak=0.002, opponent="trainer", k_play=0.02):
    def f():
        from sim.env import CREnv
        return CREnv(opponent=opponent, noise=(NOISE if noise else None), seed=1000 + rank, k_trade=k_trade, k_leak=k_leak,
                     k_play=k_play)
    return f


def evaluate(model, n, noise, seed=12345, details=False, opponent="trainer"):
    """Win/loss/draw rates vs TrainerBot; with details=True also the mean net elixir trade per game
    (elixir value we destroyed minus value they destroyed) and the share of our plays on BRIDGE_TILES."""
    from sim.env import CREnv
    env = CREnv(opponent=opponent, noise=(NOISE if noise else None), seed=seed)
    w = l = d = 0
    trades, plays, bridge = [], 0, 0
    for _ in range(n):
        obs, _ = env.reset()
        done = False
        while not done:
            a, _ = model.predict(obs, action_masks=env.action_masks(), deterministic=True)
            obs, _, done, _, info = env.step(int(a))
        w += info["winner"] == 0; l += info["winner"] == 1; d += info["winner"] is None
        g = env.game
        trades.append(g.trade[0] - g.trade[1])
        mine = [(int(x - 0.5), int(y - 0.5)) for _, team, _, x, y in g.log if team == 0]
        plays += len(mine); bridge += sum(t in BRIDGE_TILES for t in mine)
    if details:
        return w / n, l / n, d / n, float(np.mean(trades)), bridge / max(1, plays)
    return w / n, l / n, d / n


def plot(out):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    log = json.loads((Path(out) / "winrate.json").read_text())
    s = [e["steps"] / 1e6 for e in log]
    fig, ax = plt.subplots(figsize=(7, 4))
    ax.plot(s, [e["win"] for e in log], marker="o", label="win")
    ax.plot(s, [e["loss"] for e in log], marker=".", alpha=0.6, label="loss")
    ax.set_xlabel("training steps (millions, 0.5 s game time each)"); ax.set_ylabel("rate vs TrainerBot")
    if "bridge" in log[0]:
        ax.plot(s, [e["bridge"] for e in log], marker="s", alpha=0.8, label="share of plays on bridge tiles")
        ax2 = ax.twinx()
        ax2.plot(s, [e["trade"] for e in log], color="purple", marker="^", alpha=0.8, label="net elixir trade / game")
        ax2.set_ylabel("net elixir trade per game"); ax2.axhline(0, color="purple", lw=0.5, alpha=0.5)
        ax2.legend(loc="lower right")
    ax.set_ylim(0, 1); ax.grid(alpha=0.3); ax.legend(loc="upper left"); ax.set_title("MaskablePPO vs scripted training-camp bot (sim)")
    fig.tight_layout(); fig.savefig(Path(out) / "winrate.png", dpi=130)
    print(Path(out) / "winrate.png")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--steps", type=int, default=5_000_000)
    p.add_argument("--envs", type=int, default=8)
    p.add_argument("--noise", action="store_true", help="detection-style observation noise")
    p.add_argument("--eval-every", type=int, default=200_000)
    p.add_argument("--eval-games", type=int, default=40)
    p.add_argument("--out", default="rl_runs/ppo1")
    p.add_argument("--plot", default="")
    p.add_argument("--init", default="", help="start from this model.zip (e.g. rl_runs/bc/model.zip from train_bc.py)")
    p.add_argument("--lr", type=float, default=3e-4)
    p.add_argument("--ent", type=float, default=0.01)
    p.add_argument("--clip", type=float, default=0.2)
    p.add_argument("--k-trade", type=float, default=0.0, help="reward per elixir of net last-hit trade (old shaping)")
    p.add_argument("--k-play", type=float, default=0.02, help="reward per elixir of net per-play credit (dealt + absorbed)")
    p.add_argument("--k-leak", type=float, default=0.002, help="penalty per second at 10 elixir (0 = original reward)")
    p.add_argument("--opponent", default="trainer", choices=["trainer", "counter", "random"],
                   help="sim opponent for training and evaluation (counter = sim.bot.CounterBot)")
    p.add_argument("--baseline", default="", help="evaluate this model.zip in detail (100 games) and exit")
    a = p.parse_args()
    import os
    import torch
    # Cloud pods report all host cores (nproc 128 on a 21-vCPU pod): torch's default thread pool then oversubscribes
    # and every small forward pass stalls (first 40-game eval took 564 s). Cap it.
    torch.set_num_threads(int(os.environ.get("TORCH_THREADS", "4")))
    if a.plot:
        return plot(a.plot)
    from sb3_contrib import MaskablePPO
    if a.baseline:
        m = MaskablePPO.load(a.baseline, device="cpu")
        w, l, d, tr, br = evaluate(m, 100, a.noise, details=True, opponent=a.opponent)
        print(f"{a.baseline} vs {a.opponent} (100 games): win {w:.2f} loss {l:.2f} draw {d:.2f}  net trade {tr:+.1f} elixir/game  "
              f"bridge-tile share {br:.2f}")
        return
    from stable_baselines3.common.callbacks import BaseCallback
    from stable_baselines3.common.vec_env import SubprocVecEnv, VecMonitor

    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    venv = VecMonitor(SubprocVecEnv([make_env(i, a.noise, a.k_trade, a.k_leak, a.opponent, a.k_play) for i in range(a.envs)]))
    if a.init:  # fine-tune (e.g. from the behaviour-cloning warm start)
        model = MaskablePPO.load(a.init, env=venv, device="cpu",
                                 custom_objects=dict(learning_rate=a.lr, ent_coef=a.ent, clip_range=a.clip,
                                                     lr_schedule=lambda _: a.lr))
        model.learning_rate, model.ent_coef = a.lr, a.ent
        model.clip_range = lambda _: a.clip
        model._setup_lr_schedule()
    else:
        model = MaskablePPO("MlpPolicy", venv, n_steps=1024, batch_size=1024, n_epochs=4, gamma=0.995, gae_lambda=0.95,
                            learning_rate=a.lr, ent_coef=a.ent, clip_range=a.clip,
                            policy_kwargs=dict(net_arch=[256, 256]), verbose=0, device="cpu")
    log = []

    class Eval(BaseCallback):
        def __init__(self):
            super().__init__(); self.next = 0; self.t0 = time.time()

        def _on_step(self):
            if self.num_timesteps >= self.next:
                self.next += a.eval_every
                w, l, d, tr, br = evaluate(self.model, a.eval_games, a.noise, details=True, opponent=a.opponent)
                log.append(dict(steps=self.num_timesteps, win=w, loss=l, draw=d, trade=tr, bridge=br,
                                wall=round(time.time() - self.t0)))
                (out / "winrate.json").write_text(json.dumps(log, indent=1))
                self.model.save(out / "model")
                print(f"{self.num_timesteps:>9d} steps  win {w:.2f}  loss {l:.2f}  trade {tr:+.1f}  bridge {br:.2f}  "
                      f"({log[-1]['wall']} s)", flush=True)
            return True

    model.learn(a.steps, callback=Eval(), reset_num_timesteps=True)
    w, l, d, tr, br = evaluate(model, 100, a.noise, details=True, opponent=a.opponent)
    log.append(dict(steps=a.steps, win=w, loss=l, draw=d, trade=tr, bridge=br, final=True))
    (out / "winrate.json").write_text(json.dumps(log, indent=1))
    model.save(out / "model")
    print(f"final (100 games): win {w:.2f} loss {l:.2f} draw {d:.2f}  net trade {tr:+.1f}  bridge share {br:.2f}")
    plot(out)


if __name__ == "__main__":
    main()
