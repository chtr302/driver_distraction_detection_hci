"""Session video: one H.264 frame per CSV row (video frame i = frame_idx i unless listed in dropped_frame_idx).

Keeps the camera's color, not the model's gray, so later runs can compare color modes on real footage.
On the Pi the hardware encoder costs ~0.2 fps; libx264 would cost ~3.7 fps (measured 2026-10-31), so it is a dev fallback.
A bounded queue drops frames instead of ever stalling the capture loop.
"""
from __future__ import annotations

import queue
import shutil
import subprocess
import threading
import time
from pathlib import Path

import cv2
import numpy as np

BITRATE = "1500k"
NOMINAL_FPS = 15  # encoder clock; the real rate is restored by _retime() at the end
QUEUE_FRAMES = 30
PI_ENCODER_DEVICE = Path("/dev/video11")  # bcm2835-codec H.264


def find_encoder() -> str | None:
    if not shutil.which("ffmpeg"):
        return None
    if PI_ENCODER_DEVICE.exists():
        return "h264_v4l2m2m"
    listed = subprocess.run(["ffmpeg", "-hide_banner", "-encoders"], capture_output=True, text=True).stdout
    return "libx264" if "libx264" in listed else None


class VideoRecorder:
    def __init__(self, path: Path, encoder: str):
        if path.exists():
            raise FileExistsError(f"refusing to overwrite {path}")
        self.path, self.encoder = path, encoder
        self._proc = None
        self._queue: queue.Queue[bytes | None] = queue.Queue(maxsize=QUEUE_FRAMES)
        self._thread = threading.Thread(target=self._feed, daemon=True)
        self.frames = 0
        self.dropped: list[int] = []
        self.failed = False
        self._first_t = self._last_t = 0.0

    def _start(self, width: int, height: int) -> None:
        self._proc = subprocess.Popen(
            # constant input rate: wall-clock timestamps made v4l2m2m lose 80% of the frames (Pi, 2026-10-31)
            ["ffmpeg", "-n", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "yuv420p", "-s", f"{width}x{height}",
             "-r", str(NOMINAL_FPS), "-i", "-", "-c:v", self.encoder, "-b:v", BITRATE, "-pix_fmt", "yuv420p",
             "-fps_mode", "passthrough", str(self.path)],
            stdin=subprocess.PIPE, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        self._thread.start()

    def _feed(self) -> None:
        while (data := self._queue.get()) is not None:
            try:
                self._proc.stdin.write(data)
            except (BrokenPipeError, OSError):
                self.failed = True  # keep draining so the capture loop is never affected

    def write(self, rgb: np.ndarray, frame_idx: int) -> None:
        if self._proc is None:
            self._start(rgb.shape[1], rgb.shape[0])
            self._first_t = time.monotonic()
        try:
            self._queue.put_nowait(cv2.cvtColor(rgb, cv2.COLOR_RGB2YUV_I420).tobytes())
            self.frames += 1
            self._last_t = time.monotonic()
        except queue.Full:
            self.dropped.append(frame_idx)

    def _retime(self) -> float | None:
        """Rewrite timestamps without re-encoding so the file plays at the real rate; keeps the original on failure."""
        if self.frames < 2 or self._last_t <= self._first_t:
            return None
        fps = (self.frames - 1) / (self._last_t - self._first_t)
        tmp = self.path.with_suffix(".retimed.mp4")
        rc = subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-itsscale", f"{NOMINAL_FPS / fps:.6f}", "-i", str(self.path),
                             "-c", "copy", "-movflags", "+faststart", str(tmp)],
                            stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, timeout=120).returncode
        if rc == 0:
            tmp.replace(self.path)
            return round(fps, 2)
        tmp.unlink(missing_ok=True)
        return None

    def _count_encoded(self) -> int | None:
        if not shutil.which("ffprobe"):
            return None
        out = subprocess.run(["ffprobe", "-v", "error", "-count_packets", "-select_streams", "v:0", "-show_entries",
                              "stream=nb_read_packets", "-of", "csv=p=0", str(self.path)], capture_output=True, text=True, timeout=60)
        return int(out.stdout.strip().rstrip(",")) if out.stdout.strip().rstrip(",").isdigit() else None

    def close(self) -> dict:
        rc = None
        if self._proc is not None:
            self._queue.put(None)
            self._thread.join(timeout=30)
            try:
                self._proc.stdin.close()
            except OSError:
                pass
            try:
                rc = self._proc.wait(timeout=60)
            except subprocess.TimeoutExpired:
                self._proc.kill()
                rc = -1
        ok = rc == 0 and not self.failed and self.path.exists()
        fps = self._retime() if ok else None
        encoded = self._count_encoded() if ok else None
        if encoded is not None and encoded != self.frames:
            ok = False  # the 1:1 link to CSV rows is gone: flag it instead of shipping a silently short video
        return {"file": self.path.name, "ok": ok, "frames": self.frames, "frames_encoded": encoded, "fps": fps,
                "dropped_frame_idx": self.dropped,
                "encoder": self.encoder, "bitrate": BITRATE, "color": "camera rgb, not flipped"}
