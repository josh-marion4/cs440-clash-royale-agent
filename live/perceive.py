"""Screen -> view (the dict sim/obs.build_obs expects). All frames are in the reference layout.

    Perceiver(cfg, detector).view(frame, t) -> view dict + extras for drawing

Pieces:
  * units      Detector: YoloDetector(best.pt) once trained (class -> team from the deck tables,
               badge colour as a cross-check), or BadgeDetector (level badges only: team known,
               class unknown -> zero one-hot). Position = arena_map.px_to_tile of the box centre.
               HP fraction: 1.0 for now (bar reader TODO).
  * towers     tower_hp.read_frame (bar fill); destroyed princess towers -> towers_down.
  * elixir     pink fill of the elixir bar (10 segments), with an ElixirTracker fallback
               (+1 / 2.8 s, x2 in the last 60 s, minus our plays) when the bar is unreadable.
  * hand       HandReader: gradient template match of the 4 slots + next card against
               live/card_templates/*.png (one crop per card from footage). Low-confidence -> None.
  * time       seconds since the first battle-view frame (or a CLI offset for mid-match footage).
"""
import json
import sys
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).parent.parent
sys.path[:0] = [str(ROOT), str(ROOT / "tracking")]
from arena_map import px_to_tile  # noqa: E402
from rv_common import TEAM_CLASSES, find_badges_fast, load_badges  # noqa: E402
from sim.engine import CARDS, REGULATION  # noqa: E402
from tower_hp import battle_view, read_frame  # noqa: E402

TEAM_OF = {c: (1 if t == "blue" else -1) for t, cs in TEAM_CLASSES.items() for c in cs}
TOWERS = ["our_left", "our_right", "our_king", "enemy_left", "enemy_right", "enemy_king"]


# ---- units ---------------------------------------------------------------------------
class BadgeDetector:
    """Fallback without YOLO: every level badge is a unit of known team, unknown class."""
    BODY_DY = 70  # badge centre -> body centre (px), as in track_badges

    def __init__(self):
        self.tpl = load_badges()

    def __call__(self, frame):
        out = []
        for team, x, y, _ in find_badges_fast(frame, self.tpl):
            cx, cy = x + 16.5, y + 18.5 + self.BODY_DY
            out.append(dict(cls=None, team=1 if team == "blue" else -1, cx=cx, cy=cy, box=None))
        return out


class YoloDetector:
    def __init__(self, weights, conf=0.35, imgsz=1280, device="mps"):
        from ultralytics import YOLO
        self.model, self.conf, self.imgsz, self.device = YOLO(weights), conf, imgsz, device

    def __call__(self, frame):
        r = self.model.predict(frame, conf=self.conf, imgsz=self.imgsz, verbose=False, device=self.device)[0]
        out = []
        for (x0, y0, x1, y1), k in zip(r.boxes.xyxy.tolist(), r.boxes.cls.tolist()):
            cls = r.names[int(k)]
            if cls not in TEAM_OF:
                continue
            out.append(dict(cls=cls, team=TEAM_OF[cls], cx=(x0 + x1) / 2, cy=(y0 + y1) / 2, box=(x0, y0, x1, y1)))
        return out


# ---- elixir ----------------------------------------------------------------------------
def read_elixir(frame, cfg):
    e = cfg["elixir_bar"]
    hsv = cv2.cvtColor(frame[min(e["rows"]):max(e["rows"]) + 1, e["x0"] - 10:e["x1"] + 10], cv2.COLOR_BGR2HSV)
    rows = hsv[[r - min(e["rows"]) for r in e["rows"]]]
    pink = (rows[..., 0] > 135) & (rows[..., 0] < 170) & (rows[..., 1] > 90) & (rows[..., 2] > 150)
    col = pink.mean(0) > 0.6
    xs = np.nonzero(col)[0]
    if len(xs) == 0:
        return None
    x_end = e["x0"] - 10 + xs.max()
    return float(np.clip(10 * (x_end - e["x0"]) / (e["x1"] - e["x0"]), 0, 10))


class ElixirTracker:
    def __init__(self, start=5.0):
        self.e, self.t = start, None

    def update(self, t, reading=None):
        if self.t is not None:
            rate = (2.0 if t >= REGULATION - 60 else 1.0) / 2.8
            self.e = min(10.0, self.e + rate * (t - self.t))
        self.t = t
        if reading is not None:
            self.e = reading
        return self.e

    def spend(self, card):
        self.e = max(0.0, self.e - CARDS[card]["cost"])


# ---- hand ------------------------------------------------------------------------------
def _grad(img):
    g = cv2.GaussianBlur(cv2.cvtColor(img, cv2.COLOR_BGR2GRAY).astype(np.float32), (3, 3), 0)
    m = cv2.magnitude(cv2.Sobel(g, cv2.CV_32F, 1, 0), cv2.Sobel(g, cv2.CV_32F, 0, 1))
    return m / (m.mean() + 1e-6)


class HandReader:
    PAD, MIN_SCORE = 20, 0.6

    def __init__(self, cfg, templates=Path(__file__).parent / "card_templates"):
        self.cfg = cfg
        self.T = {}
        s = cfg.get("card_scale", 1.0)  # hand cards relative to the iPhone templates (BlueStacks 1440x2560: 1.10)
        for p in sorted(Path(templates).glob("*.png")):
            g = _grad(cv2.imread(str(p)))[30:-50, 20:-20]  # card art only (skip border and cost drop)
            big = g if s == 1.0 else cv2.resize(g, None, fx=s, fy=s, interpolation=cv2.INTER_LINEAR)
            self.T[p.stem] = (big, cv2.resize(g, None, fx=0.5, fy=0.5, interpolation=cv2.INTER_AREA))

    def _match(self, frame, cx, cy, w, h, small):
        p = self.PAD
        win = frame[max(0, int(cy - h / 2 - p)):int(cy + h / 2 + p), max(0, int(cx - w / 2 - p)):int(cx + w / 2 + p)]  # clamp: negative = wrap-around
        if win.size == 0:
            return None, 0.0
        G = _grad(win)
        best, bs = None, -1.0
        for name, (t, ts) in self.T.items():
            tt = ts if small else t
            if tt.shape[0] > G.shape[0] or tt.shape[1] > G.shape[1]:
                continue
            s = float(cv2.matchTemplate(G, tt, cv2.TM_CCOEFF_NORMED).max())
            if s > bs:
                best, bs = name, s
        if best is None or best == "_empty" or bs < self.MIN_SCORE:
            return None, bs
        return best, bs

    def read(self, frame):
        w, h = 180, 220
        hand = [self._match(frame, x, y, w, h, False)[0] for x, y in self.cfg["hand_slots"]]
        nx, ny = self.cfg["next_card"]
        nxt = self._match(frame, nx, ny, w / 2, h / 2, True)[0]
        return hand, nxt


# ---- everything --------------------------------------------------------------------------
ARENA_BG = cv2.imread(str(ROOT / "arena_bg.png"))


def arena_diff(frame):
    """Median |frame - arena_bg| over the arena at low res. Battle frames ~20-80 (tinted / busy ones
    higher), menus, chests and end screens > 100 (same test as build_backgrounds.py)."""
    a = cv2.resize(frame[250:2080, :1180], (59, 92)).astype(int)
    b = cv2.resize(ARENA_BG[250:2080], (59, 92)).astype(int)
    return float(np.median(np.abs(a - b).sum(2)))


class Perceiver:
    NEW_MATCH_GAP = 5.0  # s without a battle frame -> next battle is a new match (reset clock + memory)

    def __init__(self, cfg, detector, t0=None, match_t_offset=0.0):
        self.cfg, self.det = cfg, detector
        self.last_battle = None
        self.hand_reader = HandReader(cfg)
        self.elixir = ElixirTracker()
        self.t0, self.offset = t0, match_t_offset
        self.last_hand = [None] * 4
        self.last_next = None
        self.last_towers = [1.0] * 6
        self.pending = {}

    def is_battle(self, frame):
        # the card-hand panel alone isn't enough: the main menu also has a dark bottom panel
        return battle_view(frame) and arena_diff(frame) < 100

    def view(self, frame, t):
        if not self.is_battle(frame):
            return None
        if self.last_battle is not None and t - self.last_battle > self.NEW_MATCH_GAP:
            self.t0 = None  # new match: restart the match clock and forget the last one
            self.elixir = ElixirTracker()
            self.last_hand, self.last_next, self.last_towers = [None] * 4, None, [1.0] * 6
            self.offset = 0.0
        self.last_battle = t
        if self.t0 is None:
            self.t0 = t
        mt = t - self.t0 + self.offset
        dets = self.det(frame)
        units = []
        for d in dets:
            c, r = px_to_tile(d["cx"], d["cy"])
            units.append((d["cls"], d["team"], float(c), float(r), 1.0))
        tw = read_frame(frame)
        fr = []
        for i, k in enumerate(TOWERS):
            v = tw.get(k)
            last = self.last_towers[i]
            if v is None:
                # kings hide their bar while full; a princess bar that vanished after being low = destroyed,
                # otherwise it is covered by a unit/effect -> keep the last reading
                v = last if k.endswith("king") or last > 0.15 else 0.0
            elif k.endswith("king") and v <= 0.02:
                v = last  # a king at 0 means the match is over: a 0 reading mid-battle is a misread (seen live)
            elif last - v > 0.3:
                # a big one-frame drop needs to be confirmed by the next reading (covered/misread bars)
                self.pending[i] = self.pending.get(i, 0) + 1
                v = v if self.pending[i] >= 2 else last
            if v is not None and last - v <= 0.3:
                self.pending.pop(i, None)
            fr.append(float(v))
        self.last_towers = fr
        towers_down = tuple(s for s, v in (("left", fr[3]), ("right", fr[4])) if v <= 0.0)
        e = self.elixir.update(mt, read_elixir(frame, self.cfg))
        hand, nxt = self.hand_reader.read(frame)
        hand = [h if h is not None else lh for h, lh in zip(hand, self.last_hand)]  # keep last known per slot
        nxt = nxt or self.last_next
        self.last_hand, self.last_next = hand, nxt
        return dict(units=units, towers=fr, elixir=e, t=mt, hand=hand, next_card=nxt, towers_down=towers_down,
                    _dets=dets)
