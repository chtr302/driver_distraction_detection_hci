"""Distraction: the head stays turned away from the calibration pose (long glance away from the road).

Off road = face found and (|yaw - yaw_cal| > 25 deg or pitch - pitch_cal > 20 deg, i.e. looking down), or the face
is lost right after an off-road frame (the head turned too far for the face model). Off-road time accumulates;
on-road gaps shorter than 0.5 s do not reset it (head jitter). Fires at `need_s` (the driver's setting, one of
DISTRACT_S_CHOICES, default 3 s), holds until 1 s back on the road.
Measured 2026-11-23 on NTHU-18 (head_aside labels; chosen on the same data): 0.78 false/h on awake data,
42% of head_aside runs >= 3 s reached. Head pose only: eye gaze is not used yet.
"""
from __future__ import annotations

import numpy as np

from wakeguard import config as C

PITCH, YAW = 10, 11  # indices in the 13 raw features
EPS = 1e-6


class Distraction:
    def __init__(self, need_s: float = C.DISTRACT_S):
        self.need_s = need_s
        self.base_pitch = 0.0
        self.base_yaw = 0.0
        self.active = False
        self.off_s = 0.0
        self._prev_t: float | None = None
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
        if raw13 is None:
            return self._prev_off  # face lost while looking away still counts
        return bool(abs(raw13[YAW] - self.base_yaw) > C.DISTRACT_YAW_DEG
                    or raw13[PITCH] - self.base_pitch > C.DISTRACT_PITCH_DOWN_DEG)  # looking down: pitch goes up

    def step(self, t: float, raw13: np.ndarray | None) -> bool:
        """Returns True on the onset frame."""
        dt = 1.0 / C.FPS if self._prev_t is None else min(t - self._prev_t, 0.5)
        self._prev_t = t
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
