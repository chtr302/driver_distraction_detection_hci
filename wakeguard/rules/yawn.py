"""Yawn count: a soft, early sign of drowsiness, before the eyes start to close.

One yawn = jawOpen (MediaPipe blendshape, 0..1) above YAWN_JAW_OPEN for YAWN_HOLD_S. Why the hold: talking opens the
mouth in short bursts, a yawn holds it open (own data 2026-12-21, see config.py). The yawn is counted when the hold is
reached, and the mouth must stay below the threshold YAWN_CLOSE_S before the next one can count, so a long yawn with a
one-frame dip still counts once. A lost face ends the current opening.
`need` yawns within YAWN_WINDOW_S give "yawn_alert"; then the count starts again and no alert for YAWN_REFRACTORY_S.
`need` is the driver's setting, kept inside YAWN_COUNT_CHOICES.
"""
from __future__ import annotations

from wakeguard import config as C

EPS = 1e-6


class Yawn:
    def __init__(self, need: int = C.YAWN_COUNT):
        self.need = need
        self.times: list[float] = []   # yawns counted, newest last
        self._open_since: float | None = None
        self._counted = False          # the current opening has been counted
        self._closed_since: float | None = None
        self._last_alert = float("-inf")
        self.alert_n = 0               # yawns behind the last alert

    @property
    def need(self) -> int:
        return self._need

    @need.setter
    def need(self, n: int) -> None:
        if n not in C.YAWN_COUNT_CHOICES:
            raise ValueError(f"yawn count must be one of {C.YAWN_COUNT_CHOICES}")
        self._need = n

    def count(self, t: float) -> int:
        return sum(t - y <= C.YAWN_WINDOW_S + EPS for y in self.times)

    def step(self, t: float, jaw: float | None) -> list[str]:
        """Events of this frame: "yawn" when one is counted, "yawn_alert" when the count reaches `need`."""
        ev: list[str] = []
        self.times = [y for y in self.times if t - y <= C.YAWN_WINDOW_S + EPS]
        if jaw is not None and jaw > C.YAWN_JAW_OPEN:
            self._closed_since = None
            if self._open_since is None:
                self._open_since = t
            if not self._counted and t - self._open_since >= C.YAWN_HOLD_S - EPS:
                self._counted = True
                self.times.append(t)
                ev.append("yawn")
                if len(self.times) >= self.need and t - self._last_alert >= C.YAWN_REFRACTORY_S - EPS:
                    ev.append("yawn_alert")
                    self._last_alert, self.alert_n = t, len(self.times)
                    self.times = []
            return ev
        self._open_since = None
        if jaw is None:  # face lost: the opening ends here
            self._counted, self._closed_since = False, None
            return ev
        if self._closed_since is None:
            self._closed_since = t
        if t - self._closed_since >= C.YAWN_CLOSE_S - EPS:
            self._counted = False
        return ev
