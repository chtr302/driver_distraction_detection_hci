"""Buzzer rhythms, one per alert, so a driver with closed eyes can tell them apart."""
from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class Pattern:
    """(on, off) times in seconds; repeats or plays once."""
    steps: tuple[tuple[float, float], ...]
    repeat: bool

    @property
    def period(self) -> float:
        return sum(a + b for a, b in self.steps)

    def is_on(self, elapsed: float) -> bool | None:
        """Should the buzzer sound now? None when a one-time sound has ended."""
        if elapsed < 0:
            return False
        if self.repeat:
            if self.period <= 0:
                return True
            elapsed %= self.period
        elif elapsed >= self.period:
            return None
        for on_s, off_s in self.steps:
            if elapsed < on_s:
                return True
            elapsed -= on_s
            if elapsed < off_s:
                return False
            elapsed -= off_s
        return False


CONTINUOUS = {
    "silent": None,
    "distraction": Pattern(((0.10, 0.10), (0.10, 1.20)), repeat=True),
    "microsleep": Pattern(((0.25, 0.15),), repeat=True),
    "sleep": Pattern(((1.0, 0.0),), repeat=True),
}
CHIMES = {
    "l1": Pattern(((0.10, 0.10), (0.10, 0.10), (0.10, 0.0)), repeat=False),
    "yawn": Pattern(((0.30, 0.20), (0.30, 0.0)), repeat=False),
    "notice": Pattern(((0.15, 0.0),), repeat=False),
    "fault": Pattern(((1.0, 0.0),), repeat=False),
    "self_test": Pattern(((0.05, 0.0),), repeat=False),
}
