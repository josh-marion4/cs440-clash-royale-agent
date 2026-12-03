# Clash Royale agent: CS440 final project

The project overview, folder layout, run commands and results summary are in `README.md`. The simulator design is
in `sim/README.md`.

## Goal and scope
- An RL agent playing one fixed deck against the training-camp bot ("Trainer Cheddar II") in one arena. There
  are 16 cards across both decks, with no heroes and no evolutions.
- Pipeline: **vision** (YOLO trained on synthetic frames) → **tracking** → **simulator** (APK stats, movement
  fitted to tracks) → **RL** (MaskablePPO) → **live** agent.
- The user knows the game's mechanics (pathing, targeting, placement). Defer to them, and confirm rule changes
  before coding them.

## Machine, cloud and conventions
- MacBook Air, 8 GB. **Never run heavy jobs locally**: YOLO training/inference/tracking over video, or
  multi-process training/evaluation. Use a RunPod pod. Light single-process scripts, plots and LaTeX are fine.
- Ask before launching RL retrains or hour-long reruns.
- RunPod: a 4090 pod reports 128 cores but has a cgroup quota of ~18 CPUs, so set `TORCH_THREADS` and use spawn
  contexts. Models saved under Python 3.14 carry pickled schedules that segfault under 3.12;
  `rl/train_league.py` replaces lr/clip on load. Delete pods when done and confirm with `list-pods`.
- Run scripts **from the project root**: `.venv/bin/python -I <folder>/<script>.py`. Use `-I` for anything that
  reads APK-derived data. Moved scripts find the root via `Path(__file__).resolve().parents[1]`.
- Git tracks scripts, configs and small assets. Generated data stays out (see `.gitignore`).
- After changing a generator or pipeline step, rerun its gate and show the user the check image. Look at images
  yourself rather than trusting counts.

## Footage facts
- iPhone screen recordings, **1180×2556, 60 fps, HEVC**, in `footage/` (A: 7 matches, B: 8; A match 0 starts
  mid-game). An intro "VS" screen covers about the first 3 s. About 3% of frames are a zoomed-out replay/end view
  (no card hand), where bar positions and `arena_map` don't apply.
- Arena y≈250–2080, card hand from y≈2095, river y≈1190. The enemy half is tinted red (y≈350–1190) while a card
  is held.
- Badge and HP bar rules (user):
  - **Enemy troops** always show a red level badge; their HP bar appears only once damaged.
  - **Friendly troops** show nothing until damaged, then a blue badge and HP bar.
  - **Buildings** always show a badge and HP bar.
  - Team comes from the class (or badge colour), not from a YOLO class.
- Towers are level 16 (`sim/tower_levels.json`): king 7704 HP / 173 dmg / 1.0 s; princess 4858 HP / 173 dmg /
  0.8 s.
- Unit speeds: TOML Speed = tiles/min (user). The measured tiers match it.

## Game rules as modelled (user-confirmed)
- **Targeting:**
  - Walking units re-scan for the nearest valid target in sight every tick, otherwise they head for the lane
    tower.
  - An attacking unit keeps its target while it stays in range, until the target dies or leaves range.
  - Deploying/spawning units are targetable; deploy time only locks their own movement and attacks.
  - Checked by `sim/tests_targeting.py`.
- **Placement:**
  - Our half (rows 17–31) minus towers and the back-row corners. The river, including the bridges, and the enemy
    half are not placeable.
  - Taking a princess tower opens that side's pocket: rows 11–14, plus the bridge column on rows 15–16.
  - **The Inferno Tower is never placed on rows 17–19** (`arena_map.CARD_NO_ROWS`). Spells can go on any tile.
- **Walkable vs placeable** are different grids (`arena_map.walkable_grid` / `placeable_grid`). Don't mix them.
- **Card cycle:** an exact queue. The hand is the 4 front cards; a played card goes to the back. The observation
  carries opponent-cycle beliefs (`sim/obs.opponent_cycle`, `OBS_DIM` 945).
- **Per-play credit** (`Game.plays`/`credit`, `K_ABSORB` 0.5): a play earns its damage share dealt plus 0.5 × the
  share it absorbed, and spawns inherit their play. Reward weight `k_play` 0.02.
- **Movement:** flow fields fitted per type, {buildings-only, any-target} × {ground, air}, in
  `sim/pathing_fit.json` (`tracking/fit_pathing.py`). Ground units cross the river on the bridge on their deploy
  side.
- Numeric conflicts: the APK TOML wins over the wiki (`hidden_stats/`); see `sim/README.md`.

## Cards and classes
- Enemy deck: Giant, Night Witch (`dark_witch`, spawns `bats`), Electro Wizard, Fireball, Dark Prince
  (`black_knight`), Firecracker (`firecracker_dl`), Balloon, Arrows.
- Our deck: Inferno Tower, X-Bow, Elixir Golem (splits into `golemite` → `elixir_blob`), Ice Golem (`snowman`),
  Earthquake, Witch (spawns `skeleton`), Ice Spirit, Zap.
- Spells have no detector class. Unit stats come from `../data-extraction/decoded/csv_logic/*.toml`.
- Detector: 17 unit classes plus `elixir_drop` (id 17, the purple "-N" deploy-cost drop).
  - `elixir_drop` uses real cutouts only and is never hand-labelled (user). `real_val` is scored on ids 0–16.
  - The red "0.5"/"1" elixir popups are left for the model to learn as noise (user).

## Status and open issues
- **Detector:** `yolo_results/synth/weights/best.pt`, real_val mAP50 0.617.
  - **Bats** score 0.035 because of a labelling convention (loose badge-inclusive boxes). Fix later by redrawing
    the 165 boxes body-only, not from predictions.
  - Witch, Firecracker, Night Witch and X-Bow got worse with real cutouts (too few of them).
- **RL:**
  - `rl_runs/ppo_bc` (80% on the first simulator) is **incompatible with the current environment** (old
    observation, old rules).
  - On the corrected simulator, PPO from scratch (`rl_runs/ppo_scratch2_p1`, 5M steps) wins 9% against
    TrainerBot and 0% against CounterBot. It defends well but never plays the X-Bow. The scripted bot with our deck
    wins 19%.
  - Untried next steps: a RandomBot curriculum, more tower-damage reward, a stronger demonstrator, a dedicated CPU
    pod.
- **Live:** `live/perceive.py` does not feed observed opponent plays into the cycle beliefs. The live agent has
  not been evaluated against the real game.