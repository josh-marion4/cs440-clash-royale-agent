"""Pixel <-> tile mapping for the 1180x2556 recording (step 6), grid as in GameState.py.

Tile grid: 18 cols x 32 rows, row 0 = enemy back row (screen top), col 0 = screen left.
Tile (c, r) covers [c, c+1) x [r, r+1); a unit's tile position is a float (col, row).
Layout (GameState.py, half-open ranges): river rows 15-16, bridges cols 2-4 and 13-15,
princess towers cols 2-4 / 13-15 on rows 5-7 and 24-26, king towers cols 7-10 on rows
1-4 and 27-30, back rows 0 and 31 open only on cols 6-11.

Measured on arena_bg.png (camera is near-orthographic, tilted, so tiles are not square):
  x: own left/right princess towers 685 px apart = 11 tiles  -> 62.3 px/tile, col 9 at x=590 (screen centre)
  y: enemy princess towers 950 px above own        = 19 tiles -> 50.0 px/tile
     origin from the red no-deploy tint (hud/tint_mask.png), whose edges are tile lines:
     it covers rows 0-16 (enemy half + river) = y 354..1200, i.e. 846 px = 17 rows (49.8 px,
     agrees with the towers); its bottom edge y=1200 is the row-17 line -> row 16 starts at y=1150.
     Its left/right edges (x 28-36 / 1144-1152) match cols 0 and 18 (29.3 / 1150.7).
  The water strip is drawn at the bottom of the river rows (y 1179-1207); tall sprites
  (towers, units) are drawn up to ~2.5 tiles above their ground tile.
Linear in both axes; checked by drawing the grid over the arena (python arena_map.py).

Usage:
    from arena_map import px_to_tile, tile_to_px
    python arena_map.py [--out arena_grid.jpg]   # gate image: walkable | placeable (start, left/right/both towers down)

Pathfinding (walkable_grid) and placement (placeable_grid) are different rule sets.
"""
import argparse

import numpy as np

PX_PER_TILE_X = 685 / 11
PX_PER_TILE_Y = 950 / 19
X_COL9 = 590.0
Y_ROW16 = 1150.0
REF_W = 1180

COLS, ROWS = 18, 32
RIVER_ROWS = (15, 17)
LEFT_LANE, RIGHT_LANE, MIDDLE_LANE = (2, 5), (13, 16), (7, 11)


def tile_to_px(col, row, frame_w=REF_W):
    k = frame_w / REF_W
    return ((X_COL9 + (np.asarray(col) - 9) * PX_PER_TILE_X) * k,
            (Y_ROW16 + (np.asarray(row) - 16) * PX_PER_TILE_Y) * k)


def px_to_tile(x, y, frame_w=REF_W):
    k = frame_w / REF_W
    return (9 + (np.asarray(x) / k - X_COL9) / PX_PER_TILE_X,
            16 + (np.asarray(y) / k - Y_ROW16) / PX_PER_TILE_Y)


def _towers_and_corners():
    """1 on tower footprints and back-row corners (never walkable, never placeable)."""
    g = np.zeros((ROWS, COLS), np.uint8)
    for lane in (LEFT_LANE, RIGHT_LANE):
        g[5:8, lane[0]:lane[1]] = 1      # enemy princess towers
        g[24:27, lane[0]:lane[1]] = 1    # our princess towers
    g[1:5, 7:11] = 1                     # enemy king tower
    g[27:31, 7:11] = 1                   # our king tower
    g[0, :6] = g[0, 12:] = g[31, :6] = g[31, 12:] = 1  # back-row corners
    return g


def walkable_grid():
    """PATHFINDING only: 1 = a troop can walk on the tile (open ground + bridges),
    0 = tower footprint / river / back-row corner. Same 1 = open convention as GameState.py.
    This says nothing about where a card may be placed: see placeable_grid()."""
    g = 1 - _towers_and_corners()
    g[RIVER_ROWS[0]:RIVER_ROWS[1], :] = 0
    for lane in (LEFT_LANE, RIGHT_LANE):
        g[RIVER_ROWS[0]:RIVER_ROWS[1], lane[0]:lane[1]] = 1  # bridges
    return g


# Card-specific no-go zones on top of the placement rules (user, 2026-12-02): an Inferno Tower is never placed at
# the bridge, i.e. not in the 3 rows behind the river (17-19). X-Bow may still go there.
CARD_NO_ROWS = {"InfernoTower": (17, 20)}


def placeable_grid(kind="troop", enemy_towers_down=(), card=None):
    """PLACEMENT for our side (the RL action mask). 1 = the card may be dropped on the tile.
    Rules from the user (CLAUDE.md):
      spell              -> any tile
      troop / building   -> same rules: our half (rows 17-31) minus tower footprints and
                            back-row corners. The river INCLUDING bridges and the enemy half
                            (rows 0-16, tinted red in footage while a card is held) are not
                            placeable until an enemy princess tower is taken.
    enemy_towers_down: subset of {"left", "right"}. Taking an enemy princess tower opens a pocket
    (measured from the user's hover screenshots in placement_refs/ and frames/B/k0048.jpg):
      that half of rows 11-14 (left = cols 0-8, right = cols 9-17) + the middle bridge column
      (col 3 / col 14) on the river rows 15-16. Water stays unplaceable.
      ASSUMPTION to confirm with the user: the bridge column is placeable on both river rows.
    """
    if kind == "spell":
        return np.ones((ROWS, COLS), np.uint8)
    if kind not in ("troop", "building"):
        raise ValueError(kind)
    bad = set(enemy_towers_down) - {"left", "right"}
    if bad:
        raise ValueError(bad)
    g = 1 - _towers_and_corners()
    g[:RIVER_ROWS[1], :] = 0
    for side in enemy_towers_down:
        c0, c1, bridge = (0, 9, 3) if side == "left" else (9, 18, 14)
        g[11:15, c0:c1] = 1
        g[RIVER_ROWS[0]:RIVER_ROWS[1], bridge] = 1
    if card in CARD_NO_ROWS:
        r0, r1 = CARD_NO_ROWS[card]
        g[r0:r1, :] = 0
    return g


def _draw(im, g, colour, title):
    import cv2
    over = im.copy()
    for r in range(ROWS):
        for c in range(COLS):
            if not g[r, c]:
                x0, y0 = tile_to_px(c, r)
                x1, y1 = tile_to_px(c + 1, r + 1)
                cv2.rectangle(over, (int(x0), int(y0)), (int(x1), int(y1)), colour, -1)
    im = cv2.addWeighted(im, 0.6, over, 0.4, 0)
    x0, _ = tile_to_px(0, 0); x1, _ = tile_to_px(COLS, 0)
    _, y0 = tile_to_px(0, 0); _, y1 = tile_to_px(0, ROWS)
    for c in range(COLS + 1):
        x, _ = tile_to_px(c, 0)
        cv2.line(im, (int(x), int(y0)), (int(x), int(y1)), (255, 255, 255), 2 if c % 9 == 0 else 1)
    for r in range(ROWS + 1):
        _, y = tile_to_px(0, r)
        cv2.line(im, (int(x0), int(y)), (int(x1), int(y)), (255, 255, 255), 2 if r % 16 == 0 else 1)
        if r < ROWS:
            cv2.putText(im, str(r), (int(x0) - 28, int(y) + 34), cv2.FONT_HERSHEY_PLAIN, 1.6, (255, 255, 255), 2)
    cv2.rectangle(im, (0, 0), (im.shape[1], 110), (255, 255, 255), -1)
    cv2.putText(im, title, (20, 70), cv2.FONT_HERSHEY_SIMPLEX, 1.6, (0, 0, 0), 3)
    return im[:2130]


def main():
    import cv2
    p = argparse.ArgumentParser()
    p.add_argument("--bg", default="arena_bg.png")
    p.add_argument("--out", default="arena_grid.jpg")
    a = p.parse_args()
    bg = cv2.imread(a.bg)
    panels = [_draw(bg, walkable_grid(), (0, 0, 255), "WALKABLE (pathing)"),
              _draw(bg, placeable_grid("troop"), (0, 0, 255), "PLACE: start"),
              _draw(bg, placeable_grid("troop", ("left",)), (0, 0, 255), "PLACE: left down"),
              _draw(bg, placeable_grid("troop", ("right",)), (0, 0, 255), "PLACE: right down"),
              _draw(bg, placeable_grid("troop", ("left", "right")), (0, 0, 255), "PLACE: both down")]
    gap = np.full((panels[0].shape[0], 30, 3), 255, np.uint8)
    row = [x for pnl in panels for x in (pnl, gap)][:-1]
    cv2.imwrite(a.out, cv2.resize(np.hstack(row), None, fx=0.5, fy=0.5))
    print(a.out)


if __name__ == "__main__":
    main()
