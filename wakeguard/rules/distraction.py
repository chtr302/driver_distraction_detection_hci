"""Head turned away from the road (more than 25 deg sideways or 20 deg down) for need_s seconds.
Uses the head pose only, not the gaze."""
from __future__ import annotations

import numpy as np

from wakeguard import config as C

PITCH, YAW = 10, 11  # positions in the 13 raw features
EPS = 1e-6


class Distraction:
    def __init__(self, need_s: float = C.DISTRACT_S):
        self.need_s = need_s
        self.base_pitch = 0.0
        self.base_yaw = 0.0
        self.active = False
        self.off_s = 0.0
        self._prev_t: float | None = None
        self._face_t: float | None = None
        self._prev_off = False
        self._on_road_s = 0.0

    def set_baseline_from_raw(self, base13: np.ndarray) -> None:
        self.base_pitch, self.base_yaw = float(base13[PITCH]), float(base13[YAW])

    @property
    def need_s(self) -> float:
        return self._need_s

    @need_s.setter
    def need_s(self, s: float) -> None:
        if s not in C.DISTRACT_S_CHOICES:
            raise ValueError(f"distraction time must be one of {C.DISTRACT_S_CHOICES}")
        self._need_s = float(s)

    def off_road(self, raw13: np.ndarray | None) -> bool:
        """Is the head turned away? A face lost while looking away still counts."""
        if raw13 is None:
            return self._prev_off
        return bool(abs(raw13[YAW] - self.base_yaw) > C.DISTRACT_YAW_DEG
                    or raw13[PITCH] - self.base_pitch > C.DISTRACT_PITCH_DOWN_DEG)  # looking down raises the pitch

    def step(self, t: float, raw13: np.ndarray | None) -> bool:
        """Adds up the time looking away; True on the frame the alert starts.
        Without a face for NO_FACE_S nobody is known to look away: the alert ends and "no face" takes over."""
        dt = 1.0 / C.FPS if self._prev_t is None else min(t - self._prev_t, 0.5)
        self._prev_t = t
        if raw13 is not None:
            self._face_t = t
        elif self._face_t is not None and t - self._face_t > C.NO_FACE_S + EPS:
            self.active = self._prev_off = False
            self.off_s = 0.0
            return False
        off = self.off_road(raw13)
        onset = False
        if off:
            self.off_s += dt
            self._on_road_s = 0.0
            if not self.active and self.off_s >= self.need_s - EPS:
                self.active = onset = True
        else:
            self._on_road_s += dt
            if self._on_road_s > C.DISTRACT_GAP_S + EPS:
                self.off_s = 0.0
            if self.active and self._on_road_s >= C.DISTRACT_CLEAR_S - EPS:
                self.active = False
        self._prev_off = off
        return onset
