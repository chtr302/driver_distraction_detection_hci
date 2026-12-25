"""L2 (eyes closed 2 s) and L3 (3 s). Cannot be muted.
The alert ends once the eyes stay open for 1 s (L2) or 2 s (L3); a lost face does not end it."""
from __future__ import annotations

from wakeguard import config as C

EPS = 1e-6


class Microsleep:
    def __init__(self):
        self.level = 0              # 0 none, 2 microsleep, 3 sleep
        self.unresponsive = False
        self._open_since: float | None = None
        self._fired_l2 = self._fired_l3 = False

    def step(self, t: float, face: bool, closed: bool, closed_s: float) -> list[str]:
        """Returns the alerts that start on this frame."""
        ev = []
        if closed:
            self._open_since = None
            if closed_s >= C.L3_CLOSED_S - EPS and not self._fired_l3:
                self.level, self._fired_l3 = 3, True
                ev.append("L3")
            elif closed_s >= C.L2_CLOSED_S - EPS and not self._fired_l2 and self.level < 2:
                self.level, self._fired_l2 = 2, True
                ev.append("L2")
            if closed_s >= C.L3_UNRESPONSIVE_S - EPS and not self.unresponsive:
                self.unresponsive = True
                ev.append("unresponsive")
        elif face:
            if self._open_since is None:
                self._open_since = t
            open_s = t - self._open_since
            hold = C.L3_OPEN_CLEAR_S if self.level == 3 else C.L2_OPEN_CLEAR_S
            if self.level and open_s >= hold - EPS:
                self.level, self.unresponsive = 0, False
            if not self.level:
                self._fired_l2 = self._fired_l3 = False
        return ev
