"""System states, so a blind monitor says so instead of looking fine.

BOOT -> SELF_TEST -> CALIBRATING -> MONITORING <-> DEGRADED; FAULT when the camera stops.
A broken LED or buzzer is a FAULT until the program is restarted."""
from __future__ import annotations

from enum import Enum


class State(str, Enum):
    BOOT = "BOOT"
    SELF_TEST = "SELF_TEST"
    CALIBRATING = "CALIBRATING"
    MONITORING = "MONITORING"
    DEGRADED = "DEGRADED"
    FAULT = "FAULT"


ALLOWED = {
    State.BOOT: {State.SELF_TEST, State.FAULT},
    State.SELF_TEST: {State.CALIBRATING, State.FAULT},
    State.CALIBRATING: {State.MONITORING, State.FAULT},
    State.MONITORING: {State.DEGRADED, State.CALIBRATING, State.FAULT},
    State.DEGRADED: {State.MONITORING, State.CALIBRATING, State.FAULT},
    State.FAULT: {State.CALIBRATING, State.MONITORING},
}


class StateMachine:
    def __init__(self):
        self.state = State.BOOT
        self.reason = ""
        self.since = 0.0
        self.calibrated = False
        self.outputs_broken = False
        self.history: list[tuple[float, str, str, str]] = []  # (t, from, to, reason)

    def go(self, t: float, new: State, reason: str = "") -> bool:
        """Changes state; raises on a change that is not allowed."""
        if new == self.state:
            return False
        if new not in ALLOWED[self.state]:
            raise ValueError(f"illegal transition {self.state.value} -> {new.value} ({reason})")
        self.history.append((t, self.state.value, new.value, reason))
        self.state, self.reason, self.since = new, reason, t
        return True

    # --- events ---
    def self_test_done(self, t: float, ok: bool, reason: str = "", outputs_ok: bool = True) -> None:
        """Start calibrating, or fault. outputs_ok=False: the LED or buzzer failed."""
        self.outputs_broken = not outputs_ok
        self.go(t, State.CALIBRATING if ok else State.FAULT, reason or ("self-test passed" if ok else "self-test failed"))

    def calibration_done(self, t: float) -> None:
        self.calibrated = True
        self.go(t, State.MONITORING, "calibrated")

    def recalibrate(self, t: float, reason: str = "recalibrate") -> None:
        self.calibrated = False
        if self.outputs_broken:
            return
        self.go(t, State.CALIBRATING, reason)

    def degraded(self, t: float, reason: str) -> None:
        if self.state == State.MONITORING:
            self.go(t, State.DEGRADED, reason)

    def recovered(self, t: float, reason: str) -> None:
        if self.state == State.DEGRADED:
            self.go(t, State.MONITORING, reason)

    def camera_stall(self, t: float) -> None:
        if self.state != State.FAULT:
            self.go(t, State.FAULT, "camera stalled")

    def camera_back(self, t: float) -> None:
        """Frames are back: continue, or calibrate if that was not done yet. Cannot clear a broken LED or buzzer."""
        if self.state == State.FAULT and not self.outputs_broken:
            self.go(t, State.MONITORING if self.calibrated else State.CALIBRATING, "camera back")

    @property
    def runs_l2l3(self) -> bool:
        """L2/L3 also run during calibration."""
        return self.state in (State.CALIBRATING, State.MONITORING, State.DEGRADED)

    @property
    def runs_l1(self) -> bool:
        """L1 needs a finished calibration."""
        return self.state in (State.MONITORING, State.DEGRADED)
