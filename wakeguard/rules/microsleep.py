"""L2 microsleep and L3 sleep from continuous eye closure (Euro NCAP Driver Engagement v1.1, 1.3.3-1.3.5).

L2: closure >= 2.0 s; alert holds until the eyes have been open for 1 s.
L3: closure >= 3.0 s; alert holds until the eyes have been open for 2 s. Closure >= 6 s adds "unresponsive".
Neither can be muted and neither is touched by adaptation. "Open" means a frame that is not closed; a lost face is
not open (a head drop must not end the alert), so the hold timer only runs on face frames with open eyes.
"""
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
        """Returns the onsets of this frame: any of "L2", "L3", "unresponsive"."""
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
        elif face:  # eyes seen open
            if self._open_since is None:
                self._open_since = t
            open_s = t - self._open_since
            hold = C.L3_OPEN_CLEAR_S if self.level == 3 else C.L2_OPEN_CLEAR_S
            if self.level and open_s >= hold - EPS:
                self.level, self.unresponsive = 0, False
            if not self.level:
                self._fired_l2 = self._fired_l3 = False  # the next closure run may fire again
        return ev
