"""A few small face pictures of each alert, so the driver can judge it. In memory only, never on disk.
Deleted when the driver answers, when a new trip starts, when the driver changes, and at power-off."""
from __future__ import annotations

import threading
from collections import OrderedDict, deque

import cv2
import numpy as np

EVERY_S = 0.5
SIZE = 160
BEFORE_S = {"L1": (90.0, 60.0, 30.0, 0.0), "L2": (3.0, 2.0, 1.0, 0.0), "L3": (3.0, 2.0, 1.0, 0.0)}  # before the alert
MAX_ALERTS = 30


def face_picture(rgb: np.ndarray, landmarks: np.ndarray | None) -> bytes:
    """Square cut-out of the face (the whole picture without a face) as a small JPEG."""
    h, w = rgb.shape[:2]
    if landmarks is not None:
        xy = landmarks[:, :2] * (w, h)
        (x0, y0), (x1, y1) = xy.min(axis=0), xy.max(axis=0)
        cx, cy, half = (x0 + x1) / 2, (y0 + y1) / 2, 0.6 * max(x1 - x0, y1 - y0)
        cut = rgb[max(0, int(cy - half)):max(0, int(cy + half)), max(0, int(cx - half)):max(0, int(cx + half))]
        rgb = cut if cut.size else rgb
    k = SIZE / max(rgb.shape[:2])
    small = cv2.resize(rgb, (max(1, round(rgb.shape[1] * k)), max(1, round(rgb.shape[0] * k))), interpolation=cv2.INTER_AREA)
    ok, buf = cv2.imencode(".jpg", cv2.cvtColor(small, cv2.COLOR_RGB2BGR), [cv2.IMWRITE_JPEG_QUALITY, 75])
    return buf.tobytes() if ok else b""


class Photos:
    """The last 90 s of pictures, and the ones kept for alerts without an answer."""

    def __init__(self) -> None:
        self._lock = threading.Lock()  # the web server reads from its own threads
        self._recent: deque[tuple[float, bytes]] = deque()
        self._kept: OrderedDict[tuple[str, int], list[bytes]] = OrderedDict()

    def add(self, t: float, rgb: np.ndarray, landmarks: np.ndarray | None) -> None:
        """Called for every frame; takes one picture per EVERY_S."""
        if self._recent and t - self._recent[-1][0] < EVERY_S - 1e-6:
            return
        jpeg = face_picture(rgb, landmarks)
        with self._lock:
            self._recent.append((t, jpeg))
            while self._recent[0][0] < t - max(BEFORE_S["L1"]) - EVERY_S:
                self._recent.popleft()

    def keep(self, trip_id: str, alert_id: int, level: str, t: float) -> None:
        """Keeps the pictures that belong to a new alert."""
        with self._lock:
            if level not in BEFORE_S or not self._recent:
                return
            picks = {min(range(len(self._recent)), key=lambda i: abs(self._recent[i][0] - (t - b)))
                     for b in BEFORE_S[level]}
            self._kept[trip_id, alert_id] = [self._recent[i][1] for i in sorted(picks)]
            while len(self._kept) > MAX_ALERTS:
                self._kept.popitem(last=False)

    def count(self, trip_id: str, alert_id: int) -> int:
        with self._lock:
            return len(self._kept.get((trip_id, alert_id), ()))

    def get(self, trip_id: str, alert_id: int, n: int) -> bytes | None:
        with self._lock:
            kept = self._kept.get((trip_id, alert_id), [])
            return kept[n] if n < len(kept) else None

    def drop(self, trip_id: str, alert_id: int) -> None:
        with self._lock:
            self._kept.pop((trip_id, alert_id), None)

    def clear(self) -> None:
        with self._lock:
            self._recent.clear()
            self._kept.clear()
