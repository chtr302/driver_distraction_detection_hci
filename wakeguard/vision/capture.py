"""Camera sources shared by the data collector, the bench tool and (later) main.py.

Every consumer must get frames through this module so training data and runtime
see identical pixels (spec: docs/design/data-collection.md, section 3).
"""
from __future__ import annotations

import subprocess
import threading
import time
from dataclasses import dataclass
from typing import Any

import cv2
import numpy as np

from wakeguard.config import CAMERA_INDEX, FRAME_HEIGHT, FRAME_WIDTH, PI_CAMERA_ROTATION

COLOR_MODES = ("rgb", "gray3", "gray3_clahe")

_clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))


@dataclass
class Frame:
    rgb: np.ndarray      # HxWx3 uint8, RGB order, before color_mode is applied
    t_grab_ns: int       # time.monotonic_ns() right after the frame was returned


def apply_color_mode(rgb: np.ndarray, color_mode: str) -> np.ndarray:
    """Return the 3-channel RGB image fed to MediaPipe (it rejects 1-channel input)."""
    if color_mode == "rgb":
        return rgb
    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
    if color_mode == "gray3_clahe":
        gray = _clahe.apply(gray)
    elif color_mode != "gray3":
        raise ValueError(f"unknown color_mode: {color_mode}")
    return cv2.cvtColor(gray, cv2.COLOR_GRAY2RGB)


def brightness(rgb: np.ndarray) -> float:
    return float(cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY).mean())


class Picamera2Source:
    """CSI camera on the Pi. No horizontal flip: mirroring is for preview only."""

    def __init__(self, width: int = FRAME_WIDTH, height: int = FRAME_HEIGHT,
                 sensor_size: tuple[int, int] | None = None, tuning: str | None = None,
                 noise_reduction: str | None = None, fps: float | None = None,
                 rotation: int = PI_CAMERA_ROTATION):
        from libcamera import Transform
        from picamera2 import Picamera2  # only importable on the Pi

        tuning_data = Picamera2.load_tuning_file(tuning) if tuning else None
        self._cam = Picamera2(tuning=tuning_data)
        controls = {}
        if fps:
            controls["FrameRate"] = fps
        if noise_reduction:
            from libcamera import controls as lc
            controls["NoiseReductionMode"] = getattr(lc.draft.NoiseReductionModeEnum, noise_reduction)
        extra = {"raw": {"size": sensor_size}} if sensor_size else {}  # raw=None would drop the raw stream
        config = self._cam.create_video_configuration(
            main={"size": (width, height), "format": "RGB888"}, controls=controls,
            transform=Transform(hflip=rotation == 180, vflip=rotation == 180), **extra)
        self._cam.configure(config)
        applied = self._cam.camera_configuration()
        mode = (applied.get("raw") or {}).get("size") or (applied.get("sensor") or {}).get("output_size")
        self._info = {
            "backend": "picamera2", "width": width, "height": height, "flip": False, "rotation": rotation,
            "sensor_mode": list(mode) if mode else None,
            "tuning": tuning or "default", "noise_reduction": noise_reduction or "default",
        }

    def start(self) -> None:
        self._cam.start()

    def read(self) -> Frame | None:
        bgr = self._cam.capture_array("main")  # picamera2 "RGB888" is B,G,R in memory
        t = time.monotonic_ns()
        return Frame(rgb=cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB), t_grab_ns=t)

    def metadata(self) -> dict:
        return self._cam.capture_metadata()

    def stop(self) -> None:
        self._cam.stop()
        self._cam.close()

    def info(self) -> dict:
        return dict(self._info)


TUNING_DIR = "/usr/share/libcamera/ipa/rpi/vc4"
RESTART_BACKOFF_S = 5.0
HUNG_S = 10.0  # rpicam-vid runs but sends nothing for this long: restart it


class RpicamSource:
    """CSI camera via an `rpicam-vid` subprocess streaming raw I420 frames on stdout.

    Works with any Python version: MediaPipe 0.10.x needs Python <= 3.12, while the apt
    picamera2 bindings are built for the system Python 3.13. A reader thread keeps only the
    newest frame so a slow consumer never processes stale, queued frames.
    """

    def __init__(self, width: int = FRAME_WIDTH, height: int = FRAME_HEIGHT,
                 sensor_size: tuple[int, int] | None = None, tuning: str | None = None,
                 noise_reduction: str | None = None, fps: float | None = 30,
                 rotation: int = PI_CAMERA_ROTATION):
        if rotation not in (0, 180):
            raise ValueError("the sensor can only rotate by 0 or 180 degrees")
        self._w, self._h = width, height
        self._frame_bytes = width * height * 3 // 2
        self._cmd = ["rpicam-vid", "-t", "0", "-n", "--codec", "yuv420", "--flush",
                     "--width", str(width), "--height", str(height), "-o", "-"]
        if fps:
            self._cmd += ["--framerate", str(fps)]
        if rotation:
            self._cmd += ["--rotation", str(rotation)]  # done in the sensor readout: no CPU cost
        if sensor_size:
            self._cmd += ["--mode", f"{sensor_size[0]}:{sensor_size[1]}:10:P"]
        if tuning:
            self._cmd += ["--tuning-file", tuning if "/" in tuning else f"{TUNING_DIR}/{tuning}"]
        if noise_reduction:
            self._cmd += ["--denoise", noise_reduction]  # auto | off | cdn_off | cdn_fast | cdn_hq
        self._info = {
            "backend": "rpicam-vid", "width": width, "height": height, "flip": False, "rotation": rotation,
            "sensor_mode": list(sensor_size) if sensor_size else "auto",
            "tuning": tuning or "default", "noise_reduction": noise_reduction or "default",
        }
        self._proc: subprocess.Popen | None = None
        self._alive = 0.0                       # monotonic time of the last frame, or of the last start
        self._restart_at: float | None = None   # set while waiting to start an ended process again
        self._latest: Frame | None = None
        self._seq = 0
        self._read_seq = 0
        self._cond = threading.Condition()
        self.restarts = 0

    def start(self) -> None:
        self._alive = time.monotonic()
        self._proc = subprocess.Popen(self._cmd, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL,
                                      bufsize=0)
        threading.Thread(target=self._reader, args=(self._proc,), daemon=True).start()

    def _reader(self, proc: subprocess.Popen) -> None:
        """One thread per process; a thread whose process was replaced must not touch the new stream's state."""
        out: Any = proc.stdout  # a raw stream (bufsize=0)
        buf = bytearray(self._frame_bytes)
        view = memoryview(buf)
        while True:
            got = 0
            while got < self._frame_bytes:
                n = out.readinto(view[got:])
                if not n:
                    with self._cond:
                        if proc is self._proc:
                            self._latest = None
                            self._seq = -1  # stream ended
                            self._cond.notify_all()
                    return
                got += n
            t = time.monotonic_ns()
            yuv = np.frombuffer(buf, dtype=np.uint8).reshape(self._h * 3 // 2, self._w)
            rgb = cv2.cvtColor(yuv, cv2.COLOR_YUV2RGB_I420)
            with self._cond:
                if proc is not self._proc:
                    return
                self._latest = Frame(rgb=rgb, t_grab_ns=t)
                self._seq += 1
                self._cond.notify_all()

    def read(self, timeout: float = 0.5) -> Frame | None:
        """Block until a frame newer than the last one returned arrives; None on timeout (never a repeat).
        Never waits longer than that, also while rpicam-vid is down: the caller announces the fault meanwhile."""
        with self._cond:
            self._cond.wait_for(lambda: self._seq != self._read_seq, timeout=timeout)
            if self._seq > 0 and self._seq != self._read_seq:
                self._read_seq = self._seq
                self._alive = time.monotonic()
                return self._latest
            ended = self._seq == -1
        now = time.monotonic()
        if ended and self._restart_at is None:  # rpicam-vid exited (camera unplugged / probe failed): back off
            self._restart_at = now + RESTART_BACKOFF_S
        if now >= self._restart_at if self._restart_at is not None else now - self._alive > HUNG_S:
            self._restart()
        elif ended:
            time.sleep(min(timeout, 0.1))  # the wait above returns at once: do not spin
        return None

    def _restart(self) -> None:
        with self._cond:
            old, self._proc = self._proc, None  # from here on the old reader thread is ignored
            self._seq = self._read_seq = 0
            self._latest = None
        if old is not None:
            old.kill()  # no terminate-and-wait: a hung process would block the camera loop
            try:
                old.wait(timeout=0.5)
            except subprocess.TimeoutExpired:
                pass
        self.restarts += 1
        self._restart_at = None
        try:
            self.start()
        except OSError:
            self._restart_at = time.monotonic() + RESTART_BACKOFF_S

    def metadata(self) -> dict:
        return {}

    def stop(self) -> None:
        if self._proc is not None:
            self._proc.terminate()
            try:
                self._proc.wait(timeout=3)
            except subprocess.TimeoutExpired:
                self._proc.kill()

    def info(self) -> dict:
        return dict(self._info)


class Cv2Source:
    """USB/laptop webcam, for development off the Pi only."""

    def __init__(self, index: int = CAMERA_INDEX, width: int = FRAME_WIDTH, height: int = FRAME_HEIGHT):
        self._index, self._width, self._height = index, width, height
        self._cap: Any = None  # cv2.VideoCapture once started

    def start(self) -> None:
        self._cap = cv2.VideoCapture(self._index)
        self._cap.set(cv2.CAP_PROP_FRAME_WIDTH, self._width)
        self._cap.set(cv2.CAP_PROP_FRAME_HEIGHT, self._height)
        if not self._cap.isOpened():
            raise RuntimeError(f"cannot open camera index {self._index}")

    def read(self) -> Frame | None:
        ok, bgr = self._cap.read()
        t = time.monotonic_ns()
        if not ok:
            return None
        return Frame(rgb=cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB), t_grab_ns=t)

    def metadata(self) -> dict:
        return {}

    def stop(self) -> None:
        if self._cap is not None:
            self._cap.release()

    def info(self) -> dict:
        return {"backend": "cv2", "width": self._width, "height": self._height, "flip": False,
                "sensor_mode": None, "tuning": None, "noise_reduction": None}


class VideoFileSource:
    """A recorded video played at its own speed, as if it were a camera (dev, regression, demo fallback).
    read() waits until the wall clock reaches the frame's timestamp, so the app's 12 fps pacing sees real time.
    Returns None at the end of the file (the app then sees a camera stall)."""

    def __init__(self, path: str, realtime: bool = True):
        self.path, self.realtime = str(path), realtime
        self._cap: Any = None  # cv2.VideoCapture once started
        self._i = 0
        self._t0 = 0.0
        self.fps = 30.0

    def start(self) -> None:
        self._cap = cv2.VideoCapture(self.path)
        if not self._cap.isOpened():
            raise RuntimeError(f"cannot open video {self.path}")
        self.fps = self._cap.get(cv2.CAP_PROP_FPS) or 30.0
        self._t0 = time.monotonic()

    def read(self) -> Frame | None:
        ok, bgr = self._cap.read()
        if not ok:
            return None
        due = self._t0 + self._i / self.fps
        self._i += 1
        if self.realtime:
            wait = due - time.monotonic()
            if wait > 0:
                time.sleep(wait)
        return Frame(rgb=cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB), t_grab_ns=time.monotonic_ns())

    def metadata(self) -> dict:
        return {}

    def stop(self) -> None:
        if self._cap is not None:
            self._cap.release()

    def info(self) -> dict:
        return {"backend": "video", "path": self.path, "fps": self.fps}


def open_source(backend: str, **kwargs):
    if backend in ("rpicam", "picamera2"):  # callers may pass every source's options; keep only this one's
        import inspect
        cls = RpicamSource if backend == "rpicam" else Picamera2Source
        accepted = set(inspect.signature(cls.__init__).parameters) - {"self"}
        return cls(**{k: v for k, v in kwargs.items() if k in accepted})
    if backend == "video":
        return VideoFileSource(kwargs["path"], realtime=kwargs.get("realtime", True))
    if backend == "cv2":
        return Cv2Source(**{k: v for k, v in kwargs.items() if k in ("index", "width", "height")})
    raise ValueError(f"unknown backend: {backend}")
