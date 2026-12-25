"""Optional test/demo recording (`wakeguard.app --record FILE`): the camera frame the models see, with the face box,
eye points and a status bar (wall clock, state, alert level, eye-closure seconds, L1 share) burnt in.

Why: a tester alone in the car cannot film the screen and act at the same time; this file is the system's own view,
to put next to an external phone video (LED, real buzzer sound). Privacy: it writes images to disk, so it runs only
when asked for on the command line; the product default writes no image anywhere (web/preview.py).
Motion-JPEG in AVI because it is cheap to encode on the Pi (no inter-frame search). Drawing and encoding run on
their own thread (about 23 ms a frame on the Pi, worst case); the camera loop only hands the frame over, and when
the writer falls behind, video frames are dropped, never monitoring time (`dropped` counts them).
"""
from __future__ import annotations

import queue
import threading
import time
from pathlib import Path

import cv2
import numpy as np

from wakeguard.vision.features import EAR_POINTS

SIZE = (480, 360)
QUALITY = 80
LABEL = {"ok": "OK", "calibrating": "CALIBRATING", "drowsy": "L1 DROWSY", "microsleep": "L2 MICROSLEEP",
         "sleep": "L3 SLEEP", "no_face": "NO FACE", "distracted": "DISTRACTED", "fault": "FAULT",
         "degraded": "DEGRADED"}
BAR = {"green": (0, 150, 0), "yellow": (0, 190, 240), "red": (0, 0, 220), "blue": (200, 110, 30),
       "white": (230, 230, 230), "off": (60, 60, 60)}  # BGR, one per LED colour


class Recorder:
    """overlay=True: the demo view (480x360, status bar). overlay=False: the raw frame as the models see it, full size,
    for replaying the whole engine later on the dev machine (lab/eval/replay_video.py)."""

    def __init__(self, path: str | Path, fps: float = 12.0, backlog: int = 4, overlay: bool = True,
                 quality: int = QUALITY):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.fps, self.overlay, self.quality = fps, overlay, quality
        self._w: cv2.VideoWriter | None = None  # opened on the first frame, when the size is known
        self.frames = 0
        self.dropped = 0
        self._q: queue.Queue = queue.Queue(maxsize=backlog)
        self._thread = threading.Thread(target=self._run, daemon=True, name="recorder")
        self._thread.start()

    def write(self, rgb: np.ndarray, landmarks: np.ndarray | None, **status) -> None:
        """Called by the camera loop: hands the frame over without waiting."""
        try:
            self._q.put_nowait((rgb, landmarks, status, time.strftime("%H:%M:%S")))
        except queue.Full:
            self.dropped += 1

    def _open(self, size: tuple[int, int], color: bool) -> cv2.VideoWriter:
        self._w = cv2.VideoWriter(str(self.path), cv2.VideoWriter.fourcc(*"MJPG"), self.fps, size, color)
        if not self._w.isOpened():
            raise RuntimeError(f"cannot open video writer for {self.path}")
        self._w.set(cv2.VIDEOWRITER_PROP_QUALITY, self.quality)
        return self._w

    def _run(self) -> None:
        while True:
            item = self._q.get()
            if item is None:
                return
            rgb, landmarks, status, clock = item
            try:
                # raw: one gray channel (the models see gray3, so nothing is lost) and a third of the encoding work
                img = draw(rgb, landmarks, clock=clock, **status) if self.overlay else cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
                w = self._w or self._open((img.shape[1], img.shape[0]), color=img.ndim == 3)
                w.write(img)
                self.frames += 1
            except Exception:  # noqa: BLE001  a bad frame is skipped; the recording goes on
                self.dropped += 1

    def close(self) -> None:
        self._q.put(None)
        self._thread.join(timeout=10)
        if self._w is not None:
            self._w.release()


def draw(rgb: np.ndarray, landmarks: np.ndarray | None, *, clock: str, state: str, kind: str, led: str,
         closed_s: float, l1_share: float, l1_threshold: float, fps: float, ms: float) -> np.ndarray:
    img = cv2.resize(cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR), SIZE, interpolation=cv2.INTER_AREA)
    w, h = SIZE
    if landmarks is not None:
        xy = landmarks[:, :2] * (w, h)
        x0, y0 = xy.min(axis=0).astype(int)
        x1, y1 = xy.max(axis=0).astype(int)
        cv2.rectangle(img, (int(x0), int(y0)), (int(x1), int(y1)), (171, 120, 63), 2)
        for x, y in xy[EAR_POINTS].astype(int):
            cv2.circle(img, (int(x), int(y)), 2, (90, 200, 250), -1)
    colour = BAR.get(led, BAR["off"])
    cv2.rectangle(img, (0, 0), (w, 46), colour, -1)
    ink = (0, 0, 0) if led in ("yellow", "white") else (255, 255, 255)
    cv2.putText(img, LABEL.get(kind, kind.upper()), (8, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.7, ink, 2)
    cv2.putText(img, clock, (w - 98, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.6, ink, 2)
    cv2.putText(img, f"{state}  eyes closed {closed_s:.1f}s  L1 {l1_share:.0%}/{l1_threshold:.0%}",
                (8, 40), cv2.FONT_HERSHEY_SIMPLEX, 0.42, ink, 1)
    cv2.putText(img, f"{fps:.1f} fps  {ms:.0f} ms", (8, h - 8), cv2.FONT_HERSHEY_SIMPLEX, 0.42,
                (255, 255, 255), 1)
    return img
