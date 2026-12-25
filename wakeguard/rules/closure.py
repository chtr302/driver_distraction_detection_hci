"""Are the eyes closed, and for how long?

Closed = both blink scores well above and both eye openings (EAR) well below this driver's normal."""
from __future__ import annotations

import numpy as np

from wakeguard import config as C

# positions in the 13 raw features
BLINK_L, BLINK_R, EAR_L, EAR_R = 0, 1, 8, 9
FACE_GAP_S = 0.5  # seconds


class ClosureTracker:
    def __init__(self, blink_delta: float = C.CLOSURE_BLINK_DELTA, ear_ratio: float = C.CLOSURE_EAR_RATIO):
        self.blink_delta, self.ear_ratio = blink_delta, ear_ratio
        self.set_baseline(C.POP_BASE_BLINK, C.POP_BASE_EAR)
        self._last_open: float | None = None
        self._prev_t: float | None = None
        self._face_t: float | None = None
        self.closed = False
        self.duration = 0.0

    def set_baseline(self, blink: tuple[float, float], ear: tuple[float, float]) -> None:
        self.base_blink = np.asarray(blink, float)
        self.base_ear = np.asarray(ear, float)

    def set_baseline_from_raw(self, base13: np.ndarray) -> None:
        self.set_baseline((base13[BLINK_L], base13[BLINK_R]), (base13[EAR_L], base13[EAR_R]))

    def is_closed(self, raw13: np.ndarray | None) -> bool:
        """Both eyes must pass both tests."""
        if raw13 is None:
            return False
        return bool(raw13[BLINK_L] > self.base_blink[0] + self.blink_delta
                    and raw13[BLINK_R] > self.base_blink[1] + self.blink_delta
                    and raw13[EAR_L] < self.ear_ratio * self.base_ear[0]
                    and raw13[EAR_R] < self.ear_ratio * self.base_ear[1])

    def step(self, t: float, raw13: np.ndarray | None) -> float:
        """Seconds the eyes have been closed (0 = open). raw13 is None without a face.
        A face lost for up to FACE_GAP_S pauses the count; a longer loss resets it."""
        if self._prev_t is not None and t - self._prev_t > C.CAMERA_STALL_S:
            self._last_open = t - 1.0 / C.FPS  # camera gap: count from this frame
        self.closed = self.is_closed(raw13)
        if raw13 is not None:
            self._face_t = t
        if raw13 is None and self.duration > 0 and self._face_t is not None and t - self._face_t <= FACE_GAP_S + 1e-6:
            pass  # paused
        elif not self.closed:
            self._last_open = t
            self.duration = 0.0
        else:
            if self._last_open is None:  # closed since the first frame
                self._last_open = self._prev_t if self._prev_t is not None else t - 1.0 / C.FPS
            self.duration = t - self._last_open
        self._prev_t = t
        return self.duration
