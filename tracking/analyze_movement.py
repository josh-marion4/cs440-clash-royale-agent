"""Movement patterns by type from YOLO tracks (tracks/yolo_*.json, track_yolo.py), 2026-12-02.

    .venv/bin/python -I tracking/analyze_movement.py   -> report/movement_types.png, tracks/movement_stats.json

Four movement types (user): {buildings-only, any-target} x {ground, air}. Trajectories are in tiles, with the red
(enemy) team mirrored (row -> 32 - row) so both teams attack "upward". Per type: track count, cruising speed
(tiles/s, median over 1 s steps while moving), straightness (net displacement / path length, tracks >= 3 s) and,
for ground units, where they cross the river (share of crossings on the bridge columns).
"""
import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
TYPES = {
    "buildings-only, ground": {"giant", "elixir_golem", "golemite", "elixir_blob", "snowman"},
    "buildings-only, air": {"balloon"},
    "any-target, ground": {"black_knight", "witch", "dark_witch", "electro_wizard", "firecracker_dl", "skeleton",
                           "ice_spirits"},
    "any-target, air": {"bats"},
}
BRIDGE_COLS = [(2, 5), (13, 16)]


def load():
    tr = []
    for f in sorted((ROOT / "tracks").glob("yolo_[AB].json")):
        tr += json.loads(f.read_text())["tracks"]
    return tr


def norm(t):
    c, r = np.array(t["col"]), np.array(t["row"])
    if t["team"] == "red":
        r = 32 - r
    return np.array(t["t"]), c, r


def main():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    tracks = load()
    fig, axs = plt.subplots(1, 4, figsize=(13, 6.2), sharey=True)
    stats = {}
    for ax, (name, cls) in zip(axs, TYPES.items()):
        sel = [t for t in tracks if t["cls"] in cls and len(t["t"]) >= 10]
        speeds, straight, cross, n_cross = [], [], 0, 0
        for t in sel:
            ts, c, r = norm(t)
            ax.plot(c, r, lw=0.6, alpha=0.35, color="#257de0" if t["team"] == "blue" else "#f47230")
            # 1 s steps
            k = max(1, int(round(1.0 / np.median(np.diff(ts))))) if len(ts) > 2 else 1
            d = np.hypot(np.diff(c[::k]), np.diff(r[::k])) / np.maximum(1e-6, np.diff(ts[::k]))
            speeds += [x for x in d if 0.3 < x < 4.0]
            if ts[-1] - ts[0] >= 3:
                path = np.hypot(np.diff(c), np.diff(r)).sum()
                if path > 2:
                    straight.append(np.hypot(c[-1] - c[0], r[-1] - r[0]) / path)
            if "ground" in name:
                for i in range(1, len(r)):
                    if (r[i - 1] - 16) * (r[i] - 16) < 0:  # crossed the river centre line
                        n_cross += 1
                        cross += any(a <= c[i] <= b for a, b in BRIDGE_COLS)
        stats[name] = dict(tracks=len(sel), speed_median=round(float(np.median(speeds)), 2) if speeds else None,
                           straightness_median=round(float(np.median(straight)), 2) if straight else None,
                           river_crossings=n_cross, on_bridge_share=round(cross / n_cross, 2) if n_cross else None)
        ax.set_xlim(0, 18); ax.set_ylim(32, 0); ax.set_aspect("equal")
        ax.axhspan(15, 17, color="#9dc8f7", alpha=0.5)
        for a, b in BRIDGE_COLS:
            ax.axvspan(a, b, ymin=(32 - 17) / 32, ymax=(32 - 15) / 32, color="#b08a5a", alpha=0.6)
        st = stats[name]
        ax.set_title(f"{name}\nn={st['tracks']}, {st['speed_median']} tiles/s, straight {st['straightness_median']}",
                     fontsize=9, loc="left")
        ax.set_xlabel("column")
    axs[0].set_ylabel("row (both teams mirrored to attack upward)")
    fig.suptitle("Unit trajectories from YOLO tracking of the footage, by movement type (blue: ours, orange: enemy)",
                 fontsize=10, x=0.01, ha="left")
    fig.tight_layout(); fig.savefig(ROOT / "report/movement_types.png", dpi=150); plt.close(fig)
    (ROOT / "tracks/movement_stats.json").write_text(json.dumps(stats, indent=1))
    print(json.dumps(stats, indent=1))


if __name__ == "__main__":
    main()
