"""Actuators: turn a decoded action (slot, col, row) into screen input.

Clash Royale accepts tap-card-then-tap-target, so a play is two taps.
    AdbActuator(cfg)     `adb shell input tap` on the device (coordinates mapped reference -> device)
    DryRunActuator(cfg)  records plays and draws them on frames (offline testing)
"""
import subprocess
import time

import cv2

from arena_map import tile_to_px


def ref_to_device(x, y, cfg):
    sx, sy, ox, oy = cfg["ref_from_device"]
    return (x - ox) / sx, (y - oy) / sy


def target_px(col, row):
    x, y = tile_to_px(col + 0.5, row + 0.5)
    return float(x), float(y)


class AdbActuator:
    def __init__(self, cfg):
        self.cfg = cfg
        self.adb = ["adb"] + (["-s", cfg["adb_serial"]] if cfg.get("adb_serial") else [])

    def tap(self, x, y):
        dx, dy = ref_to_device(x, y, self.cfg)
        subprocess.run(self.adb + ["shell", "input", "tap", str(int(dx)), str(int(dy))], check=True)

    def play(self, slot, col, row, card=None):
        self.tap(*self.cfg["hand_slots"][slot])
        time.sleep(self.cfg.get("tap_pause", 0.08))
        self.tap(*target_px(col, row))


class DryRunActuator:
    def __init__(self, cfg):
        self.cfg, self.log = cfg, []

    def play(self, slot, col, row, card=None, t=None):
        self.log.append(dict(t=t, slot=slot, col=col, row=row, card=card))

    def draw(self, frame, recent=2.0, now=None):
        for p in self.log:
            if now is not None and p["t"] is not None and now - p["t"] > recent:
                continue
            x, y = map(int, target_px(p["col"], p["row"]))
            sx, sy = map(int, self.cfg["hand_slots"][p["slot"]])
            cv2.line(frame, (sx, sy), (x, y), (0, 255, 255), 4)
            cv2.circle(frame, (x, y), 30, (0, 255, 255), 5)
            cv2.putText(frame, f"{p['card']}", (x + 35, y), cv2.FONT_HERSHEY_SIMPLEX, 1.2, (0, 0, 0), 7)
            cv2.putText(frame, f"{p['card']}", (x + 35, y), cv2.FONT_HERSHEY_SIMPLEX, 1.2, (0, 255, 255), 3)
        return frame
