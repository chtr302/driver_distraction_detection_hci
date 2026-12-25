"""Counts yawns: the mouth wide open for 1 s. Several within 10 minutes give a soft alert."""
from __future__ import annotations

from wakeguard import config as C

EPS = 1e-6


class Yawn:
    def __init__(self, need: int = C.YAWN_COUNT):
        self.need = need
        self.times: list[float] = []   # times of the counted yawns
        self._open_since: float | None = None
        self._counted = False          # this opening is already counted
        self._closed_since: float | None = None
        self._last_alert = float("-inf")
        self.alert_n = 0

    @property
    def need(self) -> int:
        return self._need

    @need.setter
    def need(self, n: int) -> None:
        if n not in C.YAWN_COUNT_CHOICES:
            raise ValueError(f"yawn count must be one of {C.YAWN_COUNT_CHOICES}")
        self._need = n

    def count(self, t: float) -> int:
        """Yawns in the last YAWN_WINDOW_S."""
        return sum(t - y <= C.YAWN_WINDOW_S + EPS for y in self.times)

    def step(self, t: float, jaw: float | None) -> list[str]:
        """Returns "yawn" when one is counted and "yawn_alert" when there are enough. jaw is None without a face."""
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
        if jaw is None:
            self._counted, self._closed_since = False, None
            return ev
        if self._closed_since is None:
            self._closed_since = t
        if t - self._closed_since >= C.YAWN_CLOSE_S - EPS:
            self._counted = False
        return ev
