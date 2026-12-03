# real_val: real validation frames (step 3) — VERIFIED 2026-11-26

Corrected by hand in makesense.ai: 150 frames, 997 boxes, 17 classes. Gate overlays in `gate/`
(`python -I vision/check_labels.py`). Pre-labels vs corrected: precision 0.62, recall 0.38, class accuracy 0.87.
4 frames are the zoomed-out end/replay view (units ~10% smaller).
The text below describes the original pre-label workflow.

150 real gameplay frames from both recordings (`images/`), with machine pre-labels in YOLO
format (`labels/`, class ids = line order in `classes.txt`). These are only a starting point:
the mAP measured on this set is honest only after a person has corrected every frame.

## Correct in makesense.ai (runs in the browser, files stay on your machine)
1. Open https://www.makesense.ai → Get Started → drop all files from `images/` → Object Detection.
2. Labels: "Load labels from file" → `classes.txt` (keep the order, ids depend on it).
3. Actions → Import Annotations → YOLO → select all files in `labels/` (plus the images).
4. Go through every frame:
   - **Check yellow boxes first** (`review/*.jpg` shows them; low margin = the matcher was unsure).
     Most common mix-ups: `black_knight` (Dark Prince) vs `dark_witch` (Night Witch),
     `balloon` vs `giant`, small `bats` boxes landing on a bigger unit.
   - Fix the class, tighten the box to the visible body (no badge, no HP bar, no shadow).
   - **Add units with no level badge**: Witch skeletons, Ice Spirits, Elixir Blobs, Golemites,
     units whose badge is hidden by a card-name popup.
   - Delete boxes on nothing (badges on HP bars, effects, card-name text).
   - Don't label: towers / tower princesses, spells, death effects, card-name popups.
5. Actions → Export Annotations → YOLO zip → unzip over `labels/` (same file names).
6. Tell Claude it's done: it redraws the overlays (gate) and marks this set verified.

## Files
- `frames.json` — source frame, badges found, tint flag per image
- `prelabels.json` — per box: class, team, fit score, runner-up class, margin (after duplicate removal)
- `prelabels_raw.json` — before duplicate removal
- `review/` — half-size overlays: red = enemy, blue = ours, yellow = low margin (< 0.15)
