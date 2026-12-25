"""Camera sources. Data collection and the product both take frames from here."""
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
    """One image and the time it was taken."""
    rgb: np.ndarray
    t_grab_ns: int       # monotonic time


def apply_color_mode(rgb: np.ndarray, color_mode: str) -> np.ndarray:
    """The image given to the face model: gray in 3 channels, or RGB."""
    if color_mode == "rgb":
        return rgb
    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
    if color_mode == "gray3_clahe":
        gray = _clahe.apply(gray)
    elif color_mode != "gray3":
        raise ValueError(f"unknown color_mode: {color_mode}")
    return cv2.cvtColor(gray, cv2.COLOR_GRAY2RGB)


def brightness(rgb: np.ndarray) -> float:
    """Mean brightness, 0-255."""
    return float(cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY).mean())


class Picamera2Source:
    """Pi camera through picamera2."""

    def __init__(self, width: int = FRAME_WIDTH, height: int = FRAME_HEIGHT,
                 sensor_size: tuple[int, int] | None = None, tuning: str | None = None,
                 noise_reduction: str | None = None, fps: float | None = None,
                 rotation: int = PI_CAMERA_ROTATION):
        from libcamera import Transform
        from picamera2 import Picamera2

        tuning_data = Picamera2.load_tuning_file(tuning) if tuning else None
        self._cam = Picamera2(tuning=tuning_data)
        controls = {}
        if fps:
            controls["FrameRate"] = fps
        if noise_reduction:
            from libcamera import controls as lc
            controls["NoiseReductionMode"] = getattr(lc.draft.NoiseReductionModeEnum, noise_reduction)
        extra = {"raw": {"size": sensor_size}} if sensor_size else {}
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
        bgr = self._cam.capture_array("main")  # this format is really BGR in memory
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
HUNG_S = 10.0  # no frames for this long: restart


class RpicamSource:
    """Pi camera through the rpicam-vid program. Keeps only the newest frame."""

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
            self._cmd += ["--rotation", str(rotation)]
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
        self._alive = 0.0                       # time of the last frame or start
        self._restart_at: float | None = None   # when to try again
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
        """Thread that reads one process; ignored once that process is replaced."""
        out: Any = proc.stdout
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
        """The next new frame, or None after `timeout`. Also restarts a dead or hung camera."""
        with self._cond:
            self._cond.wait_for(lambda: self._seq != self._read_seq, timeout=timeout)
            if self._seq > 0 and self._seq != self._read_seq:
                self._read_seq = self._seq
                self._alive = time.monotonic()
                return self._latest
            ended = self._seq == -1
        now = time.monotonic()
        if ended and self._restart_at is None:  # process ended
            self._restart_at = now + RESTART_BACKOFF_S
        if now >= self._restart_at if self._restart_at is not None else now - self._alive > HUNG_S:
            self._restart()
        elif ended:
            time.sleep(min(timeout, 0.1))  # avoid a busy loop
        return None

    def _restart(self) -> None:
        """Kills the old process and starts a new one."""
        with self._cond:
            old, self._proc = self._proc, None
            self._seq = self._read_seq = 0
            self._latest = None
        if old is not None:
            old.kill()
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
    """USB or laptop webcam, for development."""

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
    """Plays a video file at real speed as if it were a camera."""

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
    """Creates the camera source named by `backend`."""
    if backend in ("rpicam", "picamera2"):  # keep only the options this source knows
        import inspect
        cls = RpicamSource if backend == "rpicam" else Picamera2Source
        accepted = set(inspect.signature(cls.__init__).parameters) - {"self"}
        return cls(**{k: v for k, v in kwargs.items() if k in accepted})
    if backend == "video":
        return VideoFileSource(kwargs["path"], realtime=kwargs.get("realtime", True))
    if backend == "cv2":
        return Cv2Source(**{k: v for k, v in kwargs.items() if k in ("index", "width", "height")})
    raise ValueError(f"unknown backend: {backend}")
