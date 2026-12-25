"""Buzzer rhythms. Why distinct: a driver with closed eyes cannot see the LED, so every layer must be told apart
by sound alone (scoring-water-tank.md). Each pattern is a list of (on_s, off_s) steps; `repeat` patterns loop while
their command holds, one-shot "chimes" play once.

  l1           3 short beeps, once                 drowsiness: a nudge, not an alarm
  yawn         2 medium beeps, once                yawn count reached: softer than l1 (can be muted)
  notice       1 short beep, once                  no face (at most every 5 min)
  fault        1 long beep, once per journey       the monitor cannot see
  self_test    1 very short beep, at boot
  distraction  double beep every ~1.5 s            head turned away (time set per driver)
  microsleep   0.25 s on / 0.15 s off, fast        L2, cannot be muted
  sleep        continuous tone                     L3, cannot be muted
"""
from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class Pattern:
    steps: tuple[tuple[float, float], ...]
    repeat: bool

    @property
    def period(self) -> float:
        return sum(a + b for a, b in self.steps)

    def is_on(self, elapsed: float) -> bool | None:
        """Buzzer state `elapsed` seconds after the pattern started; None when a one-shot has finished."""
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
