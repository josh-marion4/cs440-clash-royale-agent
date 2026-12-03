"""Checks for the targeting / placement rules (user, 2026-12-02).   python sim/tests_targeting.py

1. Firecracker kills an Elixir Golem -> within 0.2 s it targets a Golemite (not the lane tower).
2. Deploying units are valid targets (deploy only locks their own movement / attacks).
3. A unit attacking something in range keeps that target while a nearer one appears.
4. Inferno Tower is never placeable in rows 17-19 (any towers_down); X-Bow still is.
5. Team-1 mirrored mask == engine placement for team 1 (sim/league.mask_for), on bot-played states.
"""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent.parent))
from sim.bot import TrainerBot  # noqa: E402
from sim.engine import CARDS, Game  # noqa: E402
from sim.obs import N_TILES, legal_mask  # noqa: E402


def clear(g):
    g.units = [u for u in g.units if u.tower]


def test_firecracker_retarget():
    g = Game(seed=1); clear(g)
    fc = g.spawn("Firecracker", 1, 9.0, 18.0, deploy=0.0)
    golem = g.spawn("ElixirGolem1", 0, 9.0, 22.0, deploy=0.0)
    golem.hp = 1.0
    for _ in range(100):
        g.step()
        if not golem.alive:
            break
    assert not golem.alive, "golem should have died"
    seen = []
    for _ in range(3):  # 0.3 s
        g.step()
        seen.append(fc.target.name if fc.target is not None else None)
    assert seen[1] == "ElixirGolem2", f"Firecracker targets {seen} after the golem died (want Golemite)"
    print("1 ok  Firecracker -> Golemite after the split:", seen)


def test_deploying_targetable():
    g = Game(seed=2); clear(g)
    w = g.spawn("Witch", 0, 9.0, 22.0, deploy=0.0)
    sk = g.spawn("Skeleton", 1, 9.0, 20.0, deploy=1.0)
    assert g.valid_target(w, sk), "deploying skeleton should be targetable"
    g.step()
    assert w.target is sk, f"Witch target {w.target.name if w.target else None}"
    print("2 ok  deploying unit is targeted")


def test_lock_in_range():
    g = Game(seed=3); clear(g)
    w = g.spawn("Witch", 0, 9.0, 24.0, deploy=0.0)
    far = g.spawn("Giant", 1, 9.0, 19.5, deploy=0.0)  # in Witch range (5.5)
    far.speed = 0.0
    g.step()
    assert w.target is far
    near = g.spawn("Skeleton", 1, 9.5, 23.0, deploy=0.0)  # appears nearer
    near.speed = 0.0
    for _ in range(5):
        g.step()
    assert w.target is far, "attacking unit must keep its in-range target"
    print("3 ok  in-range target kept while a nearer unit appears")


def test_inferno_zone():
    for down in ((), ("left",), ("left", "right")):
        m = legal_mask(["InfernoTower", "Xbow", "Zap", "Witch"], 10.0, down)
        inf = m[1:1 + N_TILES].reshape(32, 18)
        xb = m[1 + N_TILES:1 + 2 * N_TILES].reshape(32, 18)
        assert inf[17:20].sum() == 0 and inf[20:].sum() > 0, "Inferno in rows 17-19"
        assert xb[17:20].sum() > 0, "X-Bow should still be placeable at the bridge"
    g = Game(seed=4)
    assert g.placeable(0, "InfernoTower")[17:20].sum() == 0 and g.placeable(1, "InfernoTower")[12:15].sum() == 0
    print("4 ok  Inferno never in rows 17-19 (team 1: rows 12-14); X-Bow still allowed")


def test_mirror_mask():
    from sim.league import decode_for, mask_for
    ok = n = 0
    for seed in range(6):
        g = Game(seed=seed); b0, b1 = TrainerBot(0, seed=1), TrainerBot(1, seed=2)
        while not g.done and g.t < 120:
            b0.act(g); b1.act(g); g.step()
            if round(g.t * 10) % 50 == 0:
                n += 1
                m = mask_for(g, 1); good = True
                for a in np.nonzero(m)[0][1::7]:
                    s_, c_, r_ = decode_for(int(a), 1)
                    good &= bool(g.placeable(1, g.hand(1)[s_])[r_, c_]) and CARDS[g.hand(1)[s_]]["cost"] <= g.elixir[1]
                ok += good
    assert ok == n, f"mirror mask mismatch {ok}/{n}"
    print(f"5 ok  team-1 mirrored mask matches engine ({ok}/{n} states)")


if __name__ == "__main__":
    test_firecracker_retarget()
    test_deploying_targetable()
    test_lock_in_range()
    test_inferno_zone()
    test_mirror_mask()
    print("all targeting / placement checks passed")
