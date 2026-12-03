# Clash Royale agent (CS440 final project)

An agent that plays one fixed deck (Inferno Tower, X-Bow, Elixir Golem, Ice Golem, Earthquake, Witch, Ice Spirit,
Zap) against the in-game training-camp bot, using only what is visible on screen.

```
footage ──► vision (YOLO, synthetic training data) ──► tracking ──► fitted movement
                                                                        │
APK stats ──► simulator (sim/) ◄────────────────────────────────────────┘
                   │
                   └─► RL (MaskablePPO, league) ──► live agent (live/)
```

## Layout
| Path | What |
|---|---|
| `vision/` | Detector data and training: atlas slicing (`slice_atlas`, `review_sheets`, `build_bodies`, `audit_bodies`), size calibration (`check_sizes`), real validation set (`pick_val_frames`, `prelabel`, `check_labels`), real SAM cutouts (`cut_real_units`, `extra_frames`, `review_cutouts`), synthetic frames (`generate_synth`, `synth_fx`, `slice_effects`, `extract_footage_fx`, `build_backgrounds`, `clean_background`), evaluation (`eval_yolo`), cloud training (`train.sh`, `CLOUD_TRAINING.md`) |
| `tracking/` | Footage analysis: badge tracking (`track_badges`, `analyze_tracks`), tower HP bars (`tower_hp`), YOLO + ByteTrack tracking (`track_yolo`), movement types and fitted flow fields (`analyze_movement`, `fit_pathing`), `check_tile_scale` |
| `sim/` | Simulator: `engine` (game rules, per-play credit), `pathing` (fitted movement), `cards` (stats from the APK), `bot` (TrainerBot, CounterBot, RandomBot), `obs` (shared observation/mask), `env` (Gymnasium), `league`, `render`, `replay`, `tests_targeting`. Design notes in `sim/README.md` |
| `rl/` | Training: `train_rl` (MaskablePPO), `train_bc` (imitation warm start), `train_league` (exploiter, PFSP, win matrix); cloud scripts `rl_cloud.sh`, `league_cloud.sh`, `rl_overnight.sh` |
| `live/` | Live agent: capture → perception → observation → policy → taps (see `live/README.md`) |
| top level | Shared modules `arena_map.py` (pixel↔tile, walkable/placeable grids), `rv_common.py` (badges, fitter, team classes), `GameState.py` (original state layout); configs (`sizes.json`, `size_scales.json`, `crop_fixes.json`, `body_groups.json`, `flying.json`, `buildings.json`, `cutout_rejects.json`); assets (`arena_bg.png`, `hud/`) |

Data folders (not in git): `footage/`, `frames/`, `sheets/`, `sliced/`, `bodies/`, `real_cutouts*/`,
`real_val/images`, `synth_ds/`, `effects/`, `backgrounds/`, `tracks/`, `models/` (SAM 2.1), `yolo_results/`
(current detector), `yolo_results_atlas/` (first detector), `rl_runs/`.

## Running
Run everything **from the project root** with the venv, and with `-I` for anything that reads APK-derived data:
```bash
.venv/bin/python -I vision/generate_synth.py --real real_cutouts --fx --n 5000 --out synth_ds   # synthetic set
.venv/bin/python -I sim/tests_targeting.py                                                       # rule checks
.venv/bin/python -I sim/render.py --us model:rl_runs/ppo_scratch2_p1/model.zip --seed 7 --out demo.mp4
.venv/bin/python -I rl/train_rl.py --baseline rl_runs/ppo_scratch2_p1/model.zip --noise --opponent trainer
```
**Cloud only** (the 8 GB Mac cannot run these): YOLO training (`bash vision/train.sh`, see
`vision/CLOUD_TRAINING.md`), YOLO tracking of the footage (`tracking/track_yolo.py run --device cuda`), and RL
training (`rl/*.sh` on a RunPod pod).

## Results
- **Detection:** real-frame mAP50 **0.617** (150 hand-labelled frames, 997 boxes) when training on synthetic frames
  built from 556 SAM-cut real units, versus 0.552 with atlas sprites.
- **Movement:** 2,096 YOLO+ByteTrack tracks, 4 movement types. Fitted flow fields cut the replay tower-HP error
  from 0.213 to 0.181.
- **RL, first simulator:** PPO from a behaviour-cloning warm start won 80% against TrainerBot (`rl_runs/ppo_bc`).
  The league exploiter reached 40% against it, and PFSP fine-tuning degraded it.
- **RL, corrected simulator** (targeting fix, Inferno placement rule, opponent cycle beliefs, per-play credit,
  fitted movement): the scripted bot playing our deck fell from 56% to 19%. PPO from scratch (5M steps) wins 9%
  against TrainerBot and 0% against CounterBot. It learned efficient defence (+30 elixir/game) but never plays the
  X-Bow.
