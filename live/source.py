"""Frame sources for the live agent. Every source returns frames in the REFERENCE layout (1180x2556)
by applying config["ref_from_device"], so all pixel geometry in the pipeline applies unchanged.

    VideoSource(path, start=0, fps=10)   recorded footage (offline testing; "time" = video time)
    AdbSource(serial="")                 an Android device over adb (`adb exec-out screencap -p`)
A scrcpy-based capture (faster) can be added behind the same read() interface.
"""
import subprocess
import time

import cv2
import numpy as np


def to_ref(frame, cfg):
    sx, sy, ox, oy = cfg["ref_from_device"]
    W, H = cfg["ref_size"]
    if (sx, sy, ox, oy) == (1.0, 1.0, 0.0, 0.0) and frame.shape[1] == W and frame.shape[0] == H:
        return frame
    M = np.float32([[sx, 0, ox], [0, sy, oy]])
    return cv2.warpAffine(frame, M, (W, H))


class VideoSource:
    def __init__(self, path, cfg, start=0.0, duration=None, fps=10):
        import sys
        from pathlib import Path
        sys.path[:0] = [str(Path(__file__).parent.parent), str(Path(__file__).parent.parent / "tracking")]
        from track_badges import frames
        self.cfg, self.fps = cfg, fps
        end = start + duration if duration else start + 10 ** 6
        self.it = frames(path, start, end, fps)

    def read(self):
        try:
            t, fr = next(self.it)
        except StopIteration:
            return None, None
        return t, to_ref(fr.copy(), self.cfg)


class StreamSource:
    """Low-latency capture: `adb exec-out screenrecord --output-format=h264 -` decoded with PyAV in a
    background thread; read() returns the newest frame. screenrecord only emits frames when the screen
    changes and stops after its time limit (180 s), so the stream is restarted when it ends.
    Measured on BlueStacks over Wi-Fi (2026-11-29): first frame 0.2 s, ~52 fps at 720x1280.
    (`screencap -p` took 4.4 s per frame there: PNG encoding on the device.)"""

    def __init__(self, cfg, size=None, bitrate=8_000_000, time_limit=None):
        import threading
        self.cfg = cfg
        self.adb = ["adb"] + (["-s", cfg["adb_serial"]] if cfg.get("adb_serial") else [])
        self.size, self.bitrate, self.time_limit = size, bitrate, time_limit
        self.restarts = 0
        self.t0 = time.time()
        self.latest, self.n = None, 0
        self.lock = threading.Lock()
        self.stop = False
        self.th = threading.Thread(target=self._run, daemon=True)
        self.th.start()

    def _run(self):
        import os
        import av
        while not self.stop:
            cmd = self.adb + ["exec-out", "screenrecord", "--output-format=h264", "--bit-rate", str(self.bitrate)]
            if self.size:
                cmd += ["--size", self.size]
            if self.time_limit:
                cmd += ["--time-limit", str(self.time_limit)]
            p = subprocess.Popen(cmd + ["-"], stdout=subprocess.PIPE, stderr=subprocess.DEVNULL)
            codec = av.CodecContext.create("h264", "r")
            fd = p.stdout.fileno()
            try:
                while not self.stop:
                    b = os.read(fd, 65536)
                    if not b:
                        break
                    for pkt in codec.parse(b):
                        for fr in codec.decode(pkt):
                            img = fr.to_ndarray(format="bgr24")
                            with self.lock:
                                self.latest, self.n = img, self.n + 1
            except Exception as e:  # noqa: BLE001  (decoder hiccup: restart the stream)
                print("stream error, restarting:", e, flush=True)
            finally:
                p.kill()
                self.restarts += 1

    def read(self, timeout=10.0):
        t_end = time.time() + timeout
        while True:
            with self.lock:
                img = self.latest
            if img is not None:
                break
            if time.time() > t_end:
                return None, None
            time.sleep(0.01)
        if self.size:  # stream was downscaled on the device: back to device pixels before mapping
            W, H = map(int, self.size.split("x"))
            dw, dh = self.cfg.get("device_size", (W, H))
            if (W, H) != (dw, dh):
                img = cv2.resize(img, (dw, dh), interpolation=cv2.INTER_LINEAR)
        return time.time() - self.t0, to_ref(img, self.cfg)

    def close(self):
        self.stop = True


class AdbSource:
    def __init__(self, cfg):
        self.cfg = cfg
        self.adb = ["adb"] + (["-s", cfg["adb_serial"]] if cfg.get("adb_serial") else [])
        self.t0 = time.time()

    def read(self):
        png = subprocess.run(self.adb + ["exec-out", "screencap", "-p"], capture_output=True, check=True).stdout
        fr = cv2.imdecode(np.frombuffer(png, np.uint8), cv2.IMREAD_COLOR)
        if fr is None:
            return None, None
        return time.time() - self.t0, to_ref(fr, self.cfg)
