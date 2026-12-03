"""Card and unit stats for the simulator, read from the APK data (run with python -I).

    python -I sim/cards.py          # writes sim/cards.json and prints a table

Sources: ../data-parsing/NN_card/toml/*.toml (unit stats, game units: 1000 = 1 tile, ms),
../data-extraction/decoded/csv_logic/spells_*.csv (elixir cost, summon count).

ASSUMPTIONS (game mechanics; to be checked by the user):
  * Speed: TOML Speed is tiles per minute (60 = 1 tile/s) - confirmed by the user. Projectile
    Speed uses the same unit (assumed; the user's reference page could not be fetched).
  * Level scaling: TOML stats are level 1. Towers: official tables in tower_levels.json (level 16).
    Cards: per-card level (CARD_LEVEL, from the user) x the game's PowerLevelMultiplier table
    (rarities.csv), rounded half-up; spawned units use their card's level.
  * Inferno damage ramps 17 -> 62 -> 331 (x level), stage change every 2 s on the same target.
  * Earthquake: 112 x level per second for 3 s, x3.5 on buildings, -40% on crown towers.
"""
import csv
import json
import math
import tomllib
from pathlib import Path

HERE = Path(__file__).parent
DP = HERE.parent.parent / "data-parsing"
CSV = HERE.parent.parent / "data-extraction" / "decoded" / "csv_logic"
TOWER_SCALE = 4858 / 1400   # only used for tower projectile data; tower hp/damage come from tower_levels.json
# Card levels in the footage (user, 2026-11-26). TOML stats are level 1 (all stored as Common); level L
# = base x PowerLevelMultiplier[L] / 100 from rarities.csv (~+10% per level), rounded half-up (user rule).
CARD_LEVEL = {"InfernoTower": 15, "Xbow": 15, "ElixirGolem": 16, "IceGolemite": 15, "Earthquake": 14, "Witch": 15,
              "IceSpirits": 16, "Zap": 14,
              "DarkPrince": 15, "ElectroWizard": 15, "DarkWitch": 15, "Giant": 15, "Balloon": 15, "Firecracker": 15,
              "Arrows": 15, "Fireball": 15}
UNIT_CARD = {"Bat": "DarkWitch", "Skeleton": "Witch", "ElixirGolem1": "ElixirGolem", "ElixirGolem2": "ElixirGolem",
             "ElixirGolem4": "ElixirGolem", "TowerPrincess": None}


def rh(x):
    """Round half up (user rule: < .5 down, >= .5 up)."""
    return int(math.floor(x + 0.5))


def level_multipliers():
    rows = list(csv.reader(open(CSV / "rarities.csv", encoding="utf-8", errors="replace")))
    col = rows[0].index("PowerLevelMultiplier")
    vals = [int(r[col]) for r in rows[2:] if len(r) > col and r[col].strip().isdigit()][:15]
    return {1: 100, **{lv + 2: v for lv, v in enumerate(vals)}}   # Common: level 2 = 110 ... 16 = 409


M = level_multipliers()


def card_scale(card):
    return M[CARD_LEVEL[card]] / 100 if card else TOWER_SCALE
TOWER_LEVEL = 16   # both sides' towers in the footage; stats from tower_levels.json (user-supplied tables)

OUR_DECK = ["Xbow", "Earthquake", "Zap", "IceGolemite", "IceSpirits", "ElixirGolem", "Witch", "InfernoTower"]
ENEMY_DECK = ["Giant", "DarkWitch", "ElectroWizard", "Fireball", "DarkPrince", "Firecracker", "Balloon", "Arrows"]
# detector class for each simulated unit (vision output -> sim / RL observation)
VISION_CLASS = {"Giant": "giant", "DarkWitch": "dark_witch", "Bat": "bats", "ElectroWizard": "electro_wizard",
                "DarkPrince": "black_knight", "Firecracker": "firecracker_dl", "Balloon": "balloon",
                "BalloonBomb": "building_mega_bomb", "InfernoTower": "building_inferno_tower", "Xbow": "building_xbow",
                "ElixirGolem1": "elixir_golem", "ElixirGolem2": "golemite", "ElixirGolem4": "elixir_blob",
                "IceGolemite": "snowman", "Witch": "witch", "Skeleton": "skeleton", "IceSpirits": "ice_spirits"}


def load_toml_entities():
    ents = {}
    for f in sorted(DP.glob("*/toml/*.toml")):
        for sec, items in tomllib.load(open(f, "rb")).items():
            for name, v in items.items():
                ents[(sec, name)] = v
    return ents


def costs():
    out = {}
    for f in ("spells_characters.csv", "spells_buildings.csv", "spells_other.csv"):
        rows = list(csv.reader(open(CSV / f, encoding="utf-8", errors="replace")))
        h = rows[0]
        for r in rows[2:]:
            if len(r) > h.index("ManaCost") and r[h.index("ManaCost")]:
                out[r[h.index("Name")]] = dict(cost=int(r[h.index("ManaCost")]),
                                               summon=r[h.index("SummonCharacter")] if "SummonCharacter" in h else "",
                                               number=int(r[h.index("SummonNumber")] or 1) if "SummonNumber" in h else 1)
    return out


def unit(v, scale, building=False):
    proj = v.get("_proj") or {}
    dmg = v.get("Damage", proj.get("Damage", 0))
    return dict(
        name=v["Name"], building=building,
        hp=rh(v.get("Hitpoints", 0) * scale), damage=rh(dmg * scale),
        hit_speed=v.get("HitSpeed", 1000) / 1000, first_hit=v.get("LoadTime", 0) / 1000,  # first_hit = TOML LoadTime
        # first attack after walking / on a new target = hit speed - load time (wiki hidden stats); a unit
        # whose load time exceeds its hit speed (Inferno Tower) takes one hit speed
        first_attack=round(max(0.0, (v.get("HitSpeed", 1000) - v.get("LoadTime", 0)) / 1000)
                           if v.get("LoadTime", 0) <= v.get("HitSpeed", 1000) else v.get("HitSpeed", 1000) / 1000, 3),
        range=v.get("Range", 0) / 1000, sight=v.get("SightRange", 5500) / 1000,
        speed=v.get("Speed", 0) / 60, deploy=v.get("DeployTime", 1000) / 1000,
        radius=v.get("CollisionRadius", 500) / 1000, mass=v.get("Mass", 4),
        flying=v.get("FlyingHeight", 0) > 0,
        hits_air=bool(v.get("AttacksAir", False)), hits_ground=bool(v.get("AttacksGround", True)),
        buildings_only=bool(v.get("TargetOnlyBuildings", False)),
        splash=(v.get("AreaDamageRadius") or proj.get("Radius", 0)) / 1000,
        lifetime=v.get("LifeTime", 0) / 1000,
        spawn=v.get("SpawnCharacter"), spawn_n=v.get("SpawnNumber", 0), spawn_every=v.get("SpawnPauseTime", 0) / 1000,
        death_spawn=v.get("DeathSpawnCharacter"), death_n=v.get("DeathSpawnCount", 1 if v.get("DeathSpawnCharacter") else 0),
        elixir_on_death=v.get("ManaOnDeathForOpponent", 0) / 1000,
        kamikaze=bool(v.get("Kamikaze", False)),
        shield=rh(v.get("ShieldHitpoints", 0) * scale), charge_damage=rh(v.get("DamageSpecial", 0) * scale),
        # projectiles: TOML Speed in tiles/min like unit speed (user: listed speeds are correct)
        proj_speed=proj.get("Speed", 0) / 60 if v.get("Projectile") else 0.0,
        proj_homing=bool(proj.get("Homing", False)),
        ignore_pushback=bool(v.get("IgnorePushback", False)),
        attack_pushback=v.get("AttackPushBack", 0) / 1000,          # Firecracker recoil (tiles)
        charge_range=v.get("ChargeRange", 0) / 100,                 # Dark Prince: 300 = 3 tiles of travel
        charge_mult=v.get("ChargeSpeedMultiplier", 100) / 100,      # 200 = 2x speed while charging
        jumps_river=bool(v.get("JumpSpeed", 0)),                    # Dark Prince jumps the river at a troop
        inferno=[rh(d * scale) for d in (v.get("Damage", 0), v.get("VariableDamage2", 0), v.get("VariableDamage3", 0))]
        if v.get("VariableDamage3") else None,
    )


def build():
    E = load_toml_entities()
    C = costs()
    get = lambda sec, n: dict(E[(sec, n)])
    units = {}
    for n in ["Giant", "DarkWitch", "Bat", "ElectroWizard", "DarkPrince", "Firecracker", "Balloon", "ElixirGolem1",
              "ElixirGolem2", "ElixirGolem4", "IceGolemite", "Witch", "Skeleton", "IceSpirits", "TowerPrincess"]:
        v = get("CHARACTER", n)
        if v.get("Projectile"):
            v["_proj"] = E.get(("PROJECTILE", v["Projectile"]), {})
        units[n] = unit(v, card_scale(UNIT_CARD.get(n, n)))
        units[n]["level"] = CARD_LEVEL.get(UNIT_CARD.get(n, n))
    # Firecracker: the rocket bursts into shrapnel on impact (TOML FirecrackerExplosion: 5 sparks, 0.4 radius,
    # 550 tiles/min, 25 dmg each, pierce). Fan 70 deg total and 4 tiles past impact: user (TOML range 5000).
    fe = E[("PROJECTILE", "FirecrackerExplosion")]
    units["Firecracker"].update(damage=0, splash=0.0, shrapnel=dict(
        n=fe["SpawnCount"], fan_deg=70.0, range=4.0, speed=fe["Speed"] / 60, radius=fe["Radius"] / 1000,
        damage=rh(fe["Damage"] * card_scale("Firecracker"))))
    # Electro Wizard: hits 2 targets + stun; deploy zap from TOML (AEO ElectroWizardZap / ElectroWizZap)
    zap = E[("AEO", "ElectroWizardZap")]
    units["ElectroWizard"].update(chain=2, stun=0.5, deploy_zap=dict(
        radius=zap["Radius"] / 1000, damage=rh(E[("DAMAGE_TYPE", "ElectroWizZap")]["BaseDamage"] * card_scale("ElectroWizard")),
        tower_damage=E[("DAMAGE_TYPE", "ElectroWizZap")]["TowerDamage"]))
    # Dark Prince charge hit: 360 deg splash 2.2 tiles (wiki area-damage table; not in the TOML)
    units["DarkPrince"].update(charge_splash=2.2)
    units["IceGolemite"].update(death_damage=rh(33 * card_scale("IceGolemite")), death_radius=2.0, death_slow=1.0)
    units["IceSpirits"].update(freeze=1.0)
    units["Balloon"].update(death_spawn=None, death_n=0, death_damage=rh(94 * card_scale("Balloon")), death_radius=3.0)
    for n in ["InfernoTower", "Xbow"]:
        v = get("BUILDING", n)
        if v.get("Projectile"):
            v["_proj"] = E.get(("PROJECTILE", v["Projectile"]), {})
        units[n] = unit(v, card_scale(n), building=True)
        units[n]["level"] = CARD_LEVEL[n]
    for n, proj in [("KingTower", "KingProjectile"), ("PrincessTower", "TowerPrincessProjectile")]:
        v = get("BUILDING", n)
        v["_proj"] = E[("PROJECTILE", proj)]
        units[n] = unit(v, TOWER_SCALE, building=True)
        hp, dmg, dps = json.loads((HERE / "tower_levels.json").read_text())[
            "king" if n == "KingTower" else "princess"][str(TOWER_LEVEL)]
        units[n].update(hp=hp, damage=dmg, hit_speed=round(dmg / dps, 2))
    spells = {
        "Zap": dict(damage=rh(75 * card_scale("Zap")), tower_damage=rh(19 * card_scale("Zap")), radius=2.5, stun=0.5, delay=0.0),
        # Arrows / Fireball fly from the caster's king tower at their projectile speed (tiles/min / 60)
        "Arrows": dict(damage=rh(48 * 3 * card_scale("Arrows")), tower_pct=0.2, radius=1.4 * 3.5 / 1.4,
                       speed=E[("PROJECTILE", "ArrowsSpell")]["Speed"] / 60),
        "Fireball": dict(damage=rh(269 * card_scale("Fireball")), tower_pct=0.23, radius=2.5,
                         speed=E[("PROJECTILE", "FireballSpell")]["Speed"] / 60,
                         pushback=E[("PROJECTILE", "FireballSpell")]["Pushback"] / 1000),
        "Earthquake": dict(damage=rh(112 * 3 * card_scale("Earthquake")), building_mult=3.5, tower_pct=0.6, radius=3.5, delay=0.0,
                           duration=3.0),
    }
    cards = {}
    for n in OUR_DECK + ENEMY_DECK:
        c = C[n]
        if n in spells:
            cards[n] = dict(kind="spell", cost=c["cost"], **spells[n])
        else:
            summon = c["summon"] or n
            if n == "ElectroWizard":
                summon = "ElectroWizard"
            kind = "building" if units[summon]["building"] else "troop"
            number = c["number"]
            if n == "IceSpirits":
                number = 1
            cards[n] = dict(kind=kind, cost=c["cost"], unit=summon, count=number)
    return dict(units=units, cards=cards, our_deck=OUR_DECK, enemy_deck=ENEMY_DECK, vision_class=VISION_CLASS,
                level_scale=dict(card_level=CARD_LEVEL, multiplier=M))


if __name__ == "__main__":
    d = build()
    (HERE / "cards.json").write_text(json.dumps(d, indent=1))
    print(f"{'unit':15s} {'hp':>6s} {'dmg':>5s} {'hit_s':>5s} {'range':>5s} {'speed':>5s} flags")
    for n, u in d["units"].items():
        flags = [k for k in ("building", "flying", "buildings_only", "kamikaze") if u.get(k)]
        print(f"{n:15s} {u['hp']:6d} {u['damage']:5d} {u['hit_speed']:5.1f} {u['range']:5.1f} {u['speed']:5.2f} {flags}")
    print({n: (c['kind'], c['cost']) for n, c in d["cards"].items()})
