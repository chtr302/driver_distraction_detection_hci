"""System life cycle. Why: an alert level alone cannot say "I am not working"; a safety monitor that is blind must
announce it instead of reporting "awake".

BOOT -> SELF_TEST -> CALIBRATING -> MONITORING <-> DEGRADED
any state -> FAULT when the camera stalls; FAULT -> CALIBRATING (not calibrated yet) or MONITORING when frames return.
L2/L3 run in CALIBRATING, MONITORING and DEGRADED (whenever a face is seen). L1 and distraction need a calibration,
so they run in MONITORING and DEGRADED only.
"""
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
        self.history: list[tuple[float, str, str, str]] = []  # (t, from, to, reason)

    def go(self, t: float, new: State, reason: str = "") -> bool:
        if new == self.state:
            return False
        if new not in ALLOWED[self.state]:
            raise ValueError(f"illegal transition {self.state.value} -> {new.value} ({reason})")
        self.history.append((t, self.state.value, new.value, reason))
        self.state, self.reason, self.since = new, reason, t
        return True

    # --- events -------------------------------------------------------------------------------------------------
    def self_test_done(self, t: float, ok: bool, reason: str = "") -> None:
        self.go(t, State.CALIBRATING if ok else State.FAULT, reason or ("self-test passed" if ok else "self-test failed"))

    def calibration_done(self, t: float) -> None:
        self.calibrated = True
        self.go(t, State.MONITORING, "calibrated")

    def recalibrate(self, t: float, reason: str = "recalibrate") -> None:
        self.calibrated = False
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
        if self.state == State.FAULT:
            self.go(t, State.MONITORING if self.calibrated else State.CALIBRATING, "camera back")

    @property
    def runs_l2l3(self) -> bool:
        return self.state in (State.CALIBRATING, State.MONITORING, State.DEGRADED)

    @property
    def runs_l1(self) -> bool:
        return self.state in (State.MONITORING, State.DEGRADED)
