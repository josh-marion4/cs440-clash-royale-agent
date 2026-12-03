# Live agent (Android via adb)

```
screen ──> live/source.py ──> live/perceive.py ──> sim/obs.build_obs ──> policy (MaskablePPO) ──> live/act.py ──> taps
           (frame, ref layout)   (view dict)          + sim/obs.legal_mask    model.predict              adb input tap
```
The observation and mask come from `sim/obs.py`, **the same code the sim env and the imitation
learning use**. A view from the screen and a view from the simulator produce identical vectors.

## Run
```bash
# offline, on recorded footage (no phone): writes an overlay video of the agent's choices
python live/agent.py --source "video:footage/<file>.MP4" --start 455 --duration 60 --dry-run \
    --model rl_runs/ppo_bc/model.zip [--weights runs/detect/synth/weights/best.pt] --out live_dryrun.mp4

# on an Android phone
python live/agent.py --source adb --model rl_runs/ppo_bc/model.zip --weights runs/detect/synth/weights/best.pt
```
Tested offline (2026-11-26, 60 s of match A2, badge detector, BC policy):
- 120 decisions, 0 illegal
- perceive + decide ≈ 190 ms median
- hand, elixir and tower readings checked against the on-screen numbers

## Connect an Android device
1. Install platform tools on the Mac: `brew install android-platform-tools`.
2. On the phone: Settings → About → tap *Build number* 7× → Developer options → enable **USB debugging**.
3. Plug in USB and accept the prompt on the phone. `adb devices` must list it. If several are
   listed, put the serial in `config.json` → `adb_serial`.
4. Optional, for a live view and faster capture: `brew install scrcpy`, then `scrcpy`. The agent
   currently captures with `adb exec-out screencap -p`, about 0.3–0.6 s per frame. A scrcpy
   capture can be added behind the same `read()` interface in `source.py`.

## Calibrate a new screen (once per device)
All pixel geometry is defined in the **reference layout** (1180×2556, the iPhone recordings):
the arena tile grid (`arena_map.py`), badge templates, tower HP bars (`tower_hp.py`), hand slots and
the elixir bar (`config.json`). A device screen is mapped into it with
`ref_from_device = [sx, sy, ox, oy]`.
1. `adb exec-out screencap -p > shot.png` during a battle.
2. Find two landmarks in `shot.png` and in a reference frame (e.g. `real_val/images/A_k0011.jpg`):
   the left edge of our left princess tower's HP bar and of the enemy right one (both y and x
   differ). Solve `x_ref = sx*x_dev + ox` and `y_ref = sy*y_dev + oy` from the two pairs.
3. Put the values in `config.json`. Then run `--source adb --dry-run` for a minute, with no taps,
   and check that the printed hand, elixir and tower values match the screen.

If the aspect ratio differs a lot from 1180:2556, the game lays out the HUD differently. The hand
slots and elixir bar may then need their own coordinates in `config.json`, while the arena mapping
still holds.

## What each piece reads, and what's still missing
| Input | How | Status |
|---|---|---|
| Units (class, team, tile) | `YoloDetector` (`--weights`); team from the class (decks are disjoint) | Waiting for the trained detector |
| Units without YOLO | `BadgeDetector`: level badges, team from badge colour, class unknown | Works (fallback/testing) |
| Unit HP fraction | Fixed at 1.0 | TODO: read the HP bar next to the badge |
| Tower HP | `tower_hp.read_frame` (bar fill), memory for covered bars | Works |
| Elixir | Pink fill of the elixir bar; time-based tracker fallback | Works |
| Hand + next card | Gradient template match vs `card_templates/*.png` (one crop per card) | Works; next card is less reliable |
| Match time | Seconds since the first battle frame (`--t-offset` for mid-match footage) | Works; a timer reader would be more robust |

## Safety
- The agent only taps inside the battle view: non-battle frames (menus, replay or end screens)
  are skipped.
- Every action passes the same legality mask as in training, so it never taps an illegal tile.
- Stop it with `Ctrl-c`. Try `--dry-run` with `--source adb` first, which watches without tapping.
