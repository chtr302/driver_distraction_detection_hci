"""Eye closure relative to the driver, and how long it has lasted (seconds, from frame timestamps).

closed = face found AND both eyeBlink > baseline + delta AND both EAR < ratio x baseline EAR.
Relative, not absolute, because absolute eyeBlink depends on the camera (own sessions sit at 0.43 with the eyes open).
Duration = time since the last frame that was not closed, so at a steady 12 fps a run of n closed frames lasts
n / 12 s (same count as lab/eval/alert_eval/ncap.py runlen).
A face lost for up to FACE_GAP_S pauses the run instead of breaking it: the detector drops single frames, and each one
used to put the count back to 0. Nothing fires during the pause (closed is False); if the eyes are closed when the
face is back, the run goes on. A longer loss breaks the run. So does a time without any frames (CAMERA_STALL_S):
nobody saw the eyes then, so it must not count as closed.
"""
from __future__ import annotations

import numpy as np

from wakeguard import config as C

# indices in the 13 raw features (wakeguard/vision/features.RAW_NAMES)
BLINK_L, BLINK_R, EAR_L, EAR_R = 0, 1, 8, 9
FACE_GAP_S = 0.5  # here, not in config.py: this file is safety-locked


class ClosureTracker:
    def __init__(self, blink_delta: float = C.CLOSURE_BLINK_DELTA, ear_ratio: float = C.CLOSURE_EAR_RATIO):
        self.blink_delta, self.ear_ratio = blink_delta, ear_ratio
        self.set_baseline(C.POP_BASE_BLINK, C.POP_BASE_EAR)
        self._last_open: float | None = None
        self._prev_t: float | None = None
        self._face_t: float | None = None  # last frame with a face
        self.closed = False
        self.duration = 0.0

    def set_baseline(self, blink: tuple[float, float], ear: tuple[float, float]) -> None:
        self.base_blink = np.asarray(blink, float)
        self.base_ear = np.asarray(ear, float)

    def set_baseline_from_raw(self, base13: np.ndarray) -> None:
        self.set_baseline((base13[BLINK_L], base13[BLINK_R]), (base13[EAR_L], base13[EAR_R]))

    def is_closed(self, raw13: np.ndarray | None) -> bool:
        if raw13 is None:
            return False
        return bool(raw13[BLINK_L] > self.base_blink[0] + self.blink_delta
                    and raw13[BLINK_R] > self.base_blink[1] + self.blink_delta
                    and raw13[EAR_L] < self.ear_ratio * self.base_ear[0]
                    and raw13[EAR_R] < self.ear_ratio * self.base_ear[1])

    def step(self, t: float, raw13: np.ndarray | None) -> float:
        """raw13 None = no face. Returns the current closure duration in seconds (0 when open)."""
        if self._prev_t is not None and t - self._prev_t > C.CAMERA_STALL_S:
            self._last_open = t - 1.0 / C.FPS  # a run can only start with this frame
        self.closed = self.is_closed(raw13)
        if raw13 is not None:
            self._face_t = t
        if raw13 is None and self.duration > 0 and self._face_t is not None and t - self._face_t <= FACE_GAP_S + 1e-6:
            pass  # paused: the duration stays as it was
        elif not self.closed:
            self._last_open = t
            self.duration = 0.0
        else:
            if self._last_open is None:  # closed on the very first frame
                self._last_open = self._prev_t if self._prev_t is not None else t - 1.0 / C.FPS
            self.duration = t - self._last_open
        self._prev_t = t
        return self.duration
