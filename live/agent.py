"""Live agent: screen -> view -> build_obs -> legal_mask -> policy -> taps.

Offline test on recorded footage (no phone needed; the footage of course doesn't react):
    python live/agent.py --source video:footage/<file>.MP4 --start 250 --duration 60 --dry-run \\
        --model rl_runs/ppo_bc/model.zip [--weights best.pt] --out live_dryrun.mp4
Android device (adb over USB; see live/README.md):
    python live/agent.py --source adb --model rl_runs/ppo_bc/model.zip --weights best.pt

The observation and mask are built by sim/obs.py, exactly as in training (no noise at play time).
Without --weights the BadgeDetector fallback is used (team known, class unknown).
"""
import argparse
import json
import sys
import time
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).parent.parent
sys.path[:0] = [str(ROOT), str(ROOT / "tracking")]
sys.path.insert(0, str(Path(__file__).parent))
from act import AdbActuator, DryRunActuator  # noqa: E402
from perceive import BadgeDetector, Perceiver, YoloDetector, arena_diff  # noqa: E402
from tower_hp import battle_view  # noqa: E402
from sim.obs import build_obs, decode, legal_mask  # noqa: E402
from source import AdbSource, StreamSource, VideoSource  # noqa: E402
import rules  # noqa: E402


def draw(frame, view, cfg, act):
    im = frame.copy()
    for d in view["_dets"]:
        col = (255, 160, 40) if d["team"] > 0 else (60, 60, 240)
        if d["box"]:
            x0, y0, x1, y1 = map(int, d["box"]); cv2.rectangle(im, (x0, y0), (x1, y1), col, 3)
        cv2.circle(im, (int(d["cx"]), int(d["cy"])), 10, col, -1)
    txt = (f"t {view['t']:.1f}s  elixir {view['elixir']:.1f}  towers " + " ".join(f"{v:.2f}" for v in view["towers"]))
    cv2.putText(im, txt, (20, 2120), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0, 0, 0), 6)
    cv2.putText(im, txt, (20, 2120), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (255, 255, 255), 2)
    for (x, y), c in zip(cfg["hand_slots"], view["hand"]):
        cv2.putText(im, str(c), (x - 90, y + 140), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 255), 2)
    cv2.putText(im, f"next {view['next_card']}", (20, 2540), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 255), 2)
    if isinstance(act, DryRunActuator):
        act.draw(im, now=view["t"])
    return im


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--source", required=True, help="video:<path>, stream (adb screenrecord, fast) or adb (screencap, slow)")
    p.add_argument("--no-rules", action="store_true", help="raw policy placement (no live/rules.py)")
    p.add_argument("--status-every", type=float, default=2.0, help="print what the agent sees every N s (0 = off)")
    p.add_argument("--start", type=float, default=0.0)
    p.add_argument("--duration", type=float, default=None)
    p.add_argument("--model", required=True)
    p.add_argument("--weights", default="", help="YOLO best.pt; empty = BadgeDetector fallback")
    p.add_argument("--dry-run", action="store_true")
    p.add_argument("--t-offset", type=float, default=0.0, help="match time at the first frame (mid-match footage)")
    p.add_argument("--out", default="")
    p.add_argument("--config", default=str(Path(__file__).parent / "config.json"))
    a = p.parse_args()
    cfg = json.loads(Path(a.config).read_text())
    from sb3_contrib import MaskablePPO
    model = MaskablePPO.load(a.model, device="cpu")
    det = YoloDetector(a.weights) if a.weights else BadgeDetector()
    per = Perceiver(cfg, det, match_t_offset=a.t_offset)
    if a.source.startswith("video:"):
        src = VideoSource(a.source.split(":", 1)[1], cfg, a.start, a.duration, fps=10)
    elif a.source == "stream":
        src = StreamSource(cfg)
    else:
        src = AdbSource(cfg)
    act = DryRunActuator(cfg) if a.dry_run or a.source.startswith("video:") else AdbActuator(cfg)
    vw = None
    next_decision, n_dec, n_play, n_illegal, lat = None, 0, 0, 0, []
    next_status = 0.0
    opp = rules.OpponentElixir()
    import torch
    tag = "DRY-RUN (no taps)" if isinstance(act, DryRunActuator) else "LIVE (tapping)"
    print(f"agent started: {tag}, source {a.source}, detector {'YOLO' if a.weights else 'badges'}", flush=True)
    rejected_saved = 0
    try:
        run_loop = True
        while run_loop:
            t, frame = src.read()
            if frame is None:
                break
            if next_decision is not None and t < next_decision and not a.out:
                continue
            t_wall = time.time()
            view = per.view(frame, t)
            if view is None:
                if a.status_every and t >= next_status:
                    bv, ad = battle_view(frame), arena_diff(frame)
                    print(f"[{t:6.1f}s] not a battle view (menu / replay / end screen) - waiting  "
                          f"[hand panel {bv}, arena diff {ad:.0f} (battle < 100)]", flush=True)
                    if per.last_battle is not None and t - per.last_battle < 60 and rejected_saved < 20:
                        Path("live/calib/rejected").mkdir(parents=True, exist_ok=True)  # mid-match rejections: keep for debugging
                        cv2.imwrite(f"live/calib/rejected/t{t:07.1f}.jpg", cv2.resize(frame, (630, 1278)))
                        rejected_saved += 1
                    next_status = t + max(a.status_every, 5.0)
                continue
            if a.status_every and t >= next_status:
                next_status = t + a.status_every
                cls = {}
                for u in view["units"]:
                    k = f"{'us' if u[1] > 0 else 'en'}:{u[0] or '?'}"
                    cls[k] = cls.get(k, 0) + 1
                print(f"[{view['t']:6.1f}s] elixir {view['elixir']:4.1f}  hand {view['hand']}  next {view['next_card']}  "
                      f"towers {' '.join(f'{v:.2f}' for v in view['towers'])}  units {len(view['units'])} {cls}", flush=True)
            if next_decision is None or t >= next_decision - 1e-6:
                next_decision = t + cfg["decision_interval"]
                obs = build_obs(view)
                mask = legal_mask(view["hand"], view["elixir"], view["towers_down"])
                if a.no_rules:
                    action = int(model.predict(obs, action_masks=mask, deterministic=True)[0])
                else:
                    if per.t0 is not None and view["t"] < 1.0:
                        opp = rules.OpponentElixir()  # new match
                    oe = opp.update(view["t"], view["units"])
                    with torch.no_grad():
                        dist = model.policy.get_distribution(torch.as_tensor(obs[None]), action_masks=mask[None])
                    probs = dist.distribution.probs[0].numpy()
                    action, info = rules.choose(probs, mask, view, oe)
                    if action or info.get("blocked"):
                        print(f"   rules: opp elixir ~{oe:.1f}, policy wants {info['wanted'][:2]} (wait {info['p_wait']}), "
                              f"blocked {info.get('blocked', [])}", flush=True)
                n_dec += 1
                if not mask[action]:
                    n_illegal += 1
                    action = 0
                if action:
                    slot, col, row = decode(action)
                    card = view["hand"][slot]
                    if card is None:  # hand slot unread: never tap blind
                        continue
                    if isinstance(act, DryRunActuator):
                        act.play(slot, col, row, card, t=view["t"])
                    else:
                        act.play(slot, col, row, card)
                    per.elixir.spend(card)
                    n_play += 1
                    print(f"t={view['t']:6.1f}s  play {card:12s} slot {slot} -> tile ({col},{row})  "
                          f"elixir {view['elixir']:.1f}", flush=True)
                lat.append(time.time() - t_wall)
            if a.out:
                im = cv2.resize(draw(frame, view, cfg, act), (590, 1278), interpolation=cv2.INTER_AREA)
                if vw is None:
                    vw = cv2.VideoWriter(a.out, cv2.VideoWriter_fourcc(*"mp4v"), 10, (590, 1278))
                vw.write(im)
    except KeyboardInterrupt:
        print("stopped (Ctrl-C)", flush=True)
    finally:
        if hasattr(src, "close"):
            src.close()
    if vw is not None:
        vw.release()
    if lat:
        print(f"decisions {n_dec}, plays {n_play}, illegal {n_illegal}, "
              f"perceive+decide latency median {np.median(lat) * 1000:.0f} ms (max {max(lat) * 1000:.0f} ms)")


if __name__ == "__main__":
    main()
