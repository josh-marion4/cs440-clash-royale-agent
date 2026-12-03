# Simulator: design and decisions

A fast 1v1 Clash Royale simulator for training an RL agent (CS440 final project, step 7 and 8
of the work plan in `../CLAUDE.md`). It plays our fixed deck (team 0, bottom) against the
training-camp bot's deck (team 1, top) on one arena. It is meant to be **fast and close enough**,
not exact: every simplification below is deliberate and listed, and the parts expected to change
(pathing, the bot) sit behind small interfaces.

```
APK TOMLs + spells_*.csv ─┐
tower_levels.json ────────┼─> cards.py ─> cards.json ─┐
                          │                            v
arena_map.py (grid, placement rules) ──────────> engine.py (Game) <── pathing.py (swappable)
                                                   │      ^
                                  bot.py (TrainerBot) ─────┘      replay.py (footage placements)
                                                   v
                                     env.py (Gymnasium CREnv) ─> ../train_rl.py (MaskablePPO)
                                                   v
                                     render.py (video + tower-HP plot)
```

## Files

| File | Role |
|---|---|
| `cards.py` | Builds `cards.json` (run `python -I sim/cards.py`, since it reads APK data). Prints a stat table to sanity-check |
| `cards.json` | Generated stats: `units`, `cards` (kind, cost, unit, count), decks, `vision_class` |
| `tower_levels.json` | Official King / Princess tower tables, levels 1–16 (supplied by the user) |
| `engine.py` | `Game`: state, card play, targeting, combat, spells, elixir, match end |
| `pathing.py` | **Placeholder** movement and pushing: `step(u, goal, dt, world)`, `separate(units, world)` |
| `bot.py` | `TrainerBot` (rule-based stand-in for Trainer Cheddar II) and `RandomBot` |
| `env.py` | `CREnv`: Gymnasium wrapper with a vision-like observation, masked discrete actions and shaped reward |
| `render.py` | Match video over `arena_bg.png` + tower-HP plot; `--us trainer\|random\|model:<zip>` |
| `replay.py` | Step-7 gate: replays placements detected in footage and compares tower HP with the real match |

## Coordinates and time
- **Grid**: 18 columns × 32 rows, from the user's earlier `GameState.py`. Positions are float tiles:
  x = column, y = row. Row 0 is the enemy back row. Team 0 lives on rows 17–31, team 1 on rows 0–14.
  The river is rows 15–16, with bridges at columns 2–4 and 13–15.
- **Pixels ↔ tiles**: `arena_map.tile_to_px` / `px_to_tile` use 62.3 px per tile in x and 50 px in y.
  Column 9 starts at x = 590 and row 16 at y = 1150 (1180-wide frames). They are anchored to the red
  no-deploy tint edges and checked against tower footprints and placement screenshots.
- **Towers** (centres): princess at (3.5 / 14.5, 25.5) for us and (…, 6.5) for the enemy; kings at
  (9, 29) and (9, 3).
- **Tick**: 0.1 s, fixed. Match is 180 s regulation + 60 s overtime. Elixir starts at 5, grows by
  1 per 2.8 s, doubles in the last 60 s of regulation (and in overtime), and is capped at 10.

## Where the numbers come from
| Quantity | Source | Status |
|---|---|---|
| Unit HP, damage, hit speed, first-hit delay, range, sight, deploy time, radius, mass, flags (air/ground/buildings-only, flying, kamikaze), spawns, death spawns, lifetime | APK TOMLs (`../data-parsing/NN_card/toml/`), game units converted (1000 = 1 tile, ms → s) | From data |
| Elixir cost, summon count | `spells_characters/buildings/other.csv` | From data |
| Tower HP, damage, hit speed | `tower_levels.json` at level 16: King 7704 / 173 / 1.0 s, Princess 4858 / 173 / 0.8 s (hit speed = damage / DPS) | **Official, from the user** |
| Unit level | Per-card levels from the user: ours Inferno 15, X-Bow 15, Elixir Golem 16, Ice Golem 15, Earthquake 14, Witch 15, Ice Spirit 16, Zap 14; the enemy deck is all 15. Stat = TOML level-1 value × the game's `PowerLevelMultiplier` (`rarities.csv`: 110, 121 … 372 at level 15, 409 at 16; ~+10%/level), **rounded half-up** (user rule). Spawned units take their card's level | **User + game table** |
| Speed | TOML `Speed` is **tiles per minute** (60 = 1 tile/s) | **Confirmed by the user**: listed speeds are correct; any mismatch is pathing/targeting |
| Projectile speed | TOML projectile `Speed` in the same unit (princess arrow 600 → 10 tiles/s, king 1000, Witch 600, Firecracker 500, X-Bow 1600, Ice Spirit 400, Fireball 600, Arrows 1100), `Homing` flag | Unit assumed to match (the user's reference page could not be fetched) |
| Attack timing semantics | `../hidden_stats/first_attack_speed.txt` (wiki): **first attack = hit speed − load time** after walking / on a new target. Units deploy with their attack **fully loaded**. A charged Dark Prince hits instantly. Numbers from the TOML | Wiki mechanics + TOML numbers; reproduces the wiki's first-attack column |
| Dark Prince charge splash 2.2 tiles (360°) | `hidden_stats/area_damage_radius.txt` (not in the TOML) | Wiki |
| Firecracker shrapnel | TOML `FirecrackerExplosion`: 5 sparks, 0.4 radius, 550 tiles/min, 25 × level each, piercing. Fan **70° total** (17.5° apart) and **4 tiles past impact**: from the user (TOML `ProjectileRange` says 5) | TOML + user |
| E-Wiz deploy zap | TOML `ElectroWizardZap`: radius 3.0, 75 × level, **no tower damage** | From data |
| Spell numbers (Zap, Arrows, Fireball, Earthquake) | Hard-coded in `cards.py` from the TOML / known card values, × level factor | Partly assumed |

## Mechanics as modelled
- **Card play** (`Game.play`): needs the card in the 4-card hand and enough elixir. The tile must be
  legal for that card (`Game.placeable`, see the next section). The card then goes to the back of the
  8-card cycle. Multi-unit cards spawn in a small ring. Electro Wizard deals a deploy zap.
- **Deploy**: units are untargetable and inactive for their TOML deploy time.
- **Targeting** (`Game.acquire`): the nearest valid target within sight range (buildings use their
  attack range). It respects air/ground and buildings-only (Giant, Balloon, Elixir Golem). With no
  target in sight, a troop heads for its lane's princess tower, then the other princess if its own is
  down, then the king. Targets are re-acquired when the current one dies, becomes invalid, or a troop
  target leaves sight + 1 tile.
- **Attacks**: deploy fully loaded (first attack as soon as a target is in range). After walking, or
  on a new target, the first attack comes after `hit speed − load time`, then every `hit_speed`.
  Resolution is the 0.1 s tick. **Projectiles**: once an
  attack completes, its projectile flies at the TOML speed and keeps flying even if the attacker
  dies. Homing shots follow the target. If the target dies mid-flight, a single-target shot is
  wasted and a splash shot explodes where the target was. Non-homing shots (Firecracker) fly to the
  target's position at the moment of firing. Melee, Inferno Tower and E-Wiz are instant.
- **Dark Prince**: after 3 tiles (`ChargeRange 300`) of uninterrupted travel he charges at 2×
  speed; the next hit deals `DamageSpecial`. If he starts attacking before 3 tiles, the distance
  resets (locked in the attack animation). **Only Zap cancels a charge** (user rule). He jumps the
  river, at normal speed, when his target is a troop.
- **Firecracker recoil**: `AttackPushBack` pushes it 1 tile away from its target on every shot.
  Its rocket flies to where the target was, then bursts into 5 piercing sparks fanned over 70°
  along the rocket's direction. Each travels 4 tiles and damages every enemy it passes, once.
- **Fireball pushback**: 1 tile away from the impact point; units with `IgnorePushback` (Giant,
  Dark Prince, Elixir Golem) are not moved. Arrows and Fireball fly from the caster's king tower,
  so their delay depends on distance.
- **Other attack rules**: Splash damage hits everything
  in radius (respecting air/ground). E-Wiz chains to a second target and stuns 0.5 s. Kamikaze units
  (Ice Spirit) explode and freeze. Inferno Tower ramps through 3 damage stages, changing every 2 s on
  the same target, and resets on retarget.
- **Spawners and death effects**: Witch spawns skeletons and Night Witch spawns bats on a timer.
  Elixir Golem → 2 Golemites → 2 Elixir Blobs each, and gives the opponent elixir on death. Balloon
  drops its death bomb. Ice Golem deals a death nova (damage + slow). Buildings lose HP over their
  lifetime.
- **Spells**: Zap (instant, stun, reduced tower damage), Arrows and Fireball (travel delay, reduced
  tower damage). Earthquake deals damage over 3 s, ×3.5 on buildings, reduced on crown towers, and
  hits ground only.
- **Towers**: princess towers are always active. **The king activates** when it takes damage or when
  either princess tower falls; until then it does not attack. Troops may attack an inactive king,
  and the first hit wakes it, as in the game. Any damage source activates it, spells included (confirmed
  by the user).
- **Match end**: 3 crowns ends the game at once. After regulation, more crowns wins. After overtime,
  a tie on crowns goes to higher total remaining tower HP (equal = draw).

## Placement vs pathfinding (two separate rule sets, from the user)
- **Walkable** (`arena_map.walkable_grid`): open ground plus bridges. Towers, river and back-row
  corners are blocked. Used by `pathing.py`.
- **Placeable**, troops and buildings (`arena_map.placeable_grid`): own half (rows 17–31) minus
  towers and corners. River and bridges are never placeable at the start.
  - Taking an enemy princess tower opens that side's pocket: rows 11–14 on that half, plus the middle
    bridge column (3 or 14) on rows 15–16.
  - Spells can go on any tile.
  - Confirmed against the user's placement screenshots (`../placement_refs/`). Whether the bridge
    column is placeable on both river rows is still assumed.
  - Team 1 uses the same grid flipped vertically.

## Pathing (`pathing.py`): placeholder, meant to be replaced
- Ground units cross only at their lane's bridge: they walk to the bridge, across, then to the goal.
- Flying units fly straight.
- Units move in straight lines at their speed (×0.65 while slowed) and slide along blocked tiles.
- **Pushing**: overlapping ground units are separated each tick; the lighter unit (TOML `Mass`) moves
  more. Buildings never move.
- The user has studied real pathing and pushing; the plan is to fit these rules to tracked
  trajectories. The two-function interface is all the engine uses, so a fitted module drops in.

## Deliberate simplifications (known gaps)
- No retarget distraction rules beyond "nearest in sight", no aggro priority, no bridge-sharing logic.

## RL wrapper (`env.py`)
- **Observation** (929 floats, built to match what the detector can see):
  - up to 40 units × [present, team ±1, class one-hot over the 17 detector classes, x/18, y/32,
    HP fraction], sorted nearest-to-our-king first. The 40-unit cap is well above the busiest
    labelled footage frame (17 units).
  - 6 tower HP fractions
  - elixir/10, time/240, overtime flag
  - hand: 4 slots + next card, one-hot over our 8 cards

  Spells are invisible, as in vision.
- **Detection noise** (optional; used in training): drop each unit with p = 0.05, jitter position by
  σ = 0.3 tiles, swap class with p = 0.02, quantise HP fraction to 0.1. This makes the policy robust
  to an imperfect detector.
- **Actions**: `Discrete(1 + 4·32·18)` = wait, or (hand slot, tile).
  - `action_masks()` allows only affordable cards on legal tiles, using the same `placeable_grid` as
    the engine, so the agent never wastes a step on illegal moves.
  - An unmasked illegal action costs −0.05.
- **Decision interval**: 0.5 s of game time per step (5 ticks). That is roughly human play rate, and
  it keeps episodes at ≤ 480 steps for PPO credit assignment.
- **Reward**:
  - ±1 at the end (0 for a draw)
  - +0.3 per crown taken / −0.3 per crown lost
  - +0.1 × (enemy tower-HP fraction lost − own tower-HP fraction lost) each step

  The dense terms give signal long before the first win; the terminal term keeps the objective
  "win the game".
- **Opponent**: `TrainerBot`, enemy deck. It defends when our troops cross (spell on clumps,
  otherwise a troop between the invaders and its towers). Otherwise it waits for 6 + random(0–3)
  elixir, then plays a tank at the back or bridge of a random lane.
- Footage shows the bot mostly plays at the bridges (right lane favoured), the back corners and
  behind its king (`../tracks/plays.png`). This can be used to tune these constants.

## Evidence from footage so far (2026-11-26)
From badge tracking of 15 matches (`../track_badges.py`, `../analyze_tracks.py`, `../tower_hp.py`):
- **Speeds**: real cruising speeds form four sharp tiers at 0.89 / 1.18 / 1.77 / 2.36 tiles/s.
  That is exactly the Speed/60 tier pattern × 1.18.
  - Horizontal and vertical speeds agree; the game clock matches real time.
  - **Decision (user)**: the TOML speeds are correct (tiles/min). The gap is to be explained by
    pathing and target selection, modelled from YOLO tracks once the detector works. The 1.18 is
    kept here as an open measurement (it may also point at the pixel→tile scale).
- **Tower HP**: read from the HP bars (fill fraction, within ~3% of the on-screen numbers).
  Princess 4858 and the king tables match the official values now used.
- **Replay gate (step 7), not passed yet**: replaying detected placements (B match 1, A match 3)
  gives damage onset at roughly the right time, but much less damage, or a collapse on one side.
  Known causes:
  - spells leave no badge, so they are missing from the replay
  - ~11% of placements have no class
  - fitter class accuracy is ~87%
  - pathing and targeting are simplified
- **RL (step 8), passed, after an imitation warm start** (`../rl_runs/rl_comparison.png`):
  - The old 65% agent (`ppo_noise`) was exploiting flaws of the uncorrected sim: cheap cards spammed
    at the bridge. On the corrected sim it loses 10/10.
  - PPO from scratch on the corrected sim: **4%** (`ppo_v2`). It never learns to save elixir for the
    5–6 cost cards.
  - Scripted bot playing our deck: 56% (674/1200 games).
  - Behaviour cloning on its won games (`train_bc.py`): **47%**.
  - PPO fine-tuned from that start (lr 1e-4, ent 0.005, clip 0.1, 8M steps): **80% over 100 final
    games** (`../rl_runs/ppo_bc/`). Demos: `demo_won_3crown_seed1.mp4`, `demo_lost_seed2.mp4`.

## TOML vs wiki conflicts (user rule: the current APK TOML wins)
`python -I sim/hidden_stats.py` prints the full table (`hidden_stats.json`). Values kept from the TOML,
with the wiki's 2020–21 value in brackets:
- **Hit speed**: Night Witch 1.3 (1.5), Bats 1.2 (1.3), Dark Prince 1.4 (1.3), Balloon 2.0 (3.0),
  Elixir Golem / Golemites / Blobs 1.1 (1.3), Skeletons 1.1 (1.0), X-Bow 0.4 (0.3).
- **Load time**: Night Witch 0.55 (0.75), Bats 0.6 (0.7), Dark Prince 1.0 (0.9), Firecracker 2.35
  (2.0), Balloon 1.8 (2.8), Skeletons 0.6 (0.5), Inferno Tower 1.2 (1.6), X-Bow 0 (0.3).
  Most first-attack values still agree (e.g. Balloon 0.2, Night Witch 0.75).
- **Collision radius**: Dark Prince 0.6 (0.75), Balloon 0.5 (0.3).
- **Sight**: Firecracker 8.0 (8.5).
- **Projectile speed**: X-Bow 1600 (1400), Firecracker rocket 500 (400).
- **Splash**: Witch 1.5 (1.0), E-Wiz deploy zap 3.0 (2.5).
- **Fireball pushback**: 1.0 (1.8 tiles).

## Open assumptions to confirm (mechanics: the user decides)
1. (Confirmed by `hidden_stats/projectile_speeds.txt`: speeds are tiles per minute.)
2. (Unit levels set per card by the user.)
3. Inferno stage every 2 s; Earthquake building and tower multipliers.
4. King activation rule; troops target nearest-in-sight else lane tower.
5. Pocket bridge column placeable on both river rows.
6. (Confirmed by the user: any damage, spells included, activates the king.)

## Running it
```bash
python -I sim/cards.py                                     # rebuild cards.json (after any stat change)
python sim/render.py --us trainer --seed 0 --out sim_demo.mp4
python rl/train_rl.py --noise --steps 8000000 --out rl_runs/ppo_noise
python rl/train_rl.py --plot rl_runs/ppo_noise                # win-rate curve
python sim/render.py --us model:rl_runs/ppo_noise/model.zip --seed 0 --out demo.mp4
python -I sim/replay.py --video B --match 1                # needs tracks/ from the footage scripts
```
