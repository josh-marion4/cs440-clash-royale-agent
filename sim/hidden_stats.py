"""Parse ../hidden_stats/*.txt (Clash Royale wiki "hidden card stats" pages, 2020-21, supplied by
the user) into sim/hidden_stats.json for our units, and print the TOML-vs-wiki conflict table.

    python -I sim/hidden_stats.py

Policy (user, 2026-11-26): on a numeric conflict the current APK TOML wins; the wiki is used for
mechanics the TOML does not explain (first-attack semantics, charge / spawn splash radii).
"""
import json
import re
from pathlib import Path

HERE = Path(__file__).parent
SRC = HERE.parent / "hidden_stats"

# sim unit name -> wiki name (prefix match on the table's first column)
WIKI = {"Giant": "Giant", "DarkWitch": "Night Witch", "Bat": "Bats", "ElectroWizard": "Electro Wizard",
        "DarkPrince": "Dark Prince", "Firecracker": "Firecracker", "Balloon": "Balloon",
        "ElixirGolem1": "Elixir Golem", "ElixirGolem2": "Elixir Golemites", "ElixirGolem4": "Elixir Blobs",
        "IceGolemite": "Ice Golem", "Witch": "Witch", "Skeleton": "Skeletons", "IceSpirits": "Ice Spirit",
        "InfernoTower": "Inferno Tower", "Xbow": "X-Bow", "PrincessTower": "Princess Tower",
        "KingTower": "King"}


def rows(fname):
    out = {}
    for line in (SRC / fname).read_text(encoding="utf-8", errors="replace").split("\n"):
        p = [x.strip() for x in line.split("\t")]
        if len(p) >= 2 and p[0] and any(re.search(r"\d", x) for x in p[1:]):
            out[p[0]] = p[1:]
    return out


def num(s):
    if s is None:
        return None
    if "instant" in s:
        return 0.0
    m = re.findall(r"[\d.]+", s)
    return float(m[0]) if m else None


def lookup(table, name, exact_first=True):
    if name in table:
        return table[name]
    keys = [k for k in table if k.startswith(name)]
    return table[keys[0]] if keys else None


def build():
    radius, mass, sight = rows("collision_radius.txt"), rows("mass.txt"), rows("sight_range.txt")
    first, proj, area = rows("first_attack_speed.txt"), rows("projectile_speeds.txt"), rows("area_damage_radius.txt")
    push = rows("pushback.txt")
    out = {}
    for sim, w in WIKI.items():
        fa = lookup(first, w)
        if w == "Dark Prince":
            fa = first.get("Dark Prince (uncharged)")
        if w.startswith("Elixir"):
            fa = first.get("Elixir Golem + Golemites + Blobs")
        pr = [v for k, v in proj.items() if k.startswith(w) or (w == "King" and k.startswith("King"))]
        out[sim] = dict(
            wiki_name=w,
            radius=num((lookup(radius, w) or [None])[0]),
            mass=num((lookup(mass, w) or [None])[0]),
            sight=num((lookup(sight, w) or [None])[0]) if not w.startswith("Elixir") else num(
                (sight.get("Elixir Golem + Golemites + Blobs") or [None])[0]),
            first_attack=num(fa[0]) if fa else None, load_time=num(fa[1]) if fa else None,
            hit_speed=num(fa[2]) if fa else None,
            proj_speed=num(pr[0][-1]) if pr else None,
        )
    out["_area_radius"] = {k: num(v[0]) for k, v in area.items()}
    out["_pushback"] = {k: num(v[0]) for k, v in push.items()}
    out["_projectile_speed"] = {k: num(v[-1]) for k, v in proj.items()}
    return out


def conflicts(hs, units):
    rows_ = []
    for sim, w in hs.items():
        if sim.startswith("_") or sim not in units:
            continue
        u = units[sim]
        sim_first = round(u["hit_speed"] - u["first_hit"], 2)  # first attack = hit speed - load time
        for key, sv, wv in (("radius", u["radius"], w["radius"]), ("mass", u["mass"], w["mass"]),
                            ("sight", u["sight"], w["sight"]), ("hit_speed", u["hit_speed"], w["hit_speed"]),
                            ("load_time", u["first_hit"], w["load_time"]),
                            ("first_attack", sim_first, w["first_attack"]),
                            ("proj_speed", round(u.get("proj_speed", 0) * 60), w["proj_speed"])):
            if wv is None or sv is None or (key == "proj_speed" and not sv):
                continue
            if abs(float(sv) - float(wv)) > 1e-6:
                rows_.append((sim, key, sv, wv))
    return rows_


if __name__ == "__main__":
    hs = build()
    (HERE / "hidden_stats.json").write_text(json.dumps(hs, indent=1))
    units = json.loads((HERE / "cards.json").read_text())["units"]
    c = conflicts(hs, units)
    print(f"{len(c)} conflicts (TOML kept):")
    print(f"{'unit':14s} {'stat':12s} {'TOML':>8s} {'wiki':>8s}")
    for r in c:
        print(f"{r[0]:14s} {r[1]:12s} {r[2]!s:>8s} {r[3]!s:>8s}")
    print("pushback:", hs["_pushback"].get("Fireball"), "| area radii:",
          {k: hs["_area_radius"][k] for k in hs["_area_radius"] if any(n in k for n in
           ("Dark Prince", "Electro Wizard", "Witch", "Firecracker", "Ice Spirit", "Ice Golem", "Death bombs"))})
