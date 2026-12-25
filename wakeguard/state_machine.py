"""System states, so a blind monitor says so instead of looking fine.

BOOT -> SELF_TEST -> STANDBY -> CALIBRATING -> MONITORING <-> DEGRADED; FAULT when the camera stops.
STANDBY: ready, but nothing is monitored until the driver starts a trip; ending the trip returns to it.
A broken LED or buzzer is a FAULT until the program is restarted."""
from __future__ import annotations

from enum import Enum


class State(str, Enum):
    BOOT = "BOOT"
    SELF_TEST = "SELF_TEST"
    STANDBY = "STANDBY"
    CALIBRATING = "CALIBRATING"
    MONITORING = "MONITORING"
    DEGRADED = "DEGRADED"
    FAULT = "FAULT"


ALLOWED = {
    State.BOOT: {State.SELF_TEST, State.FAULT},
    State.SELF_TEST: {State.STANDBY, State.CALIBRATING, State.FAULT},
    State.STANDBY: {State.CALIBRATING, State.FAULT},
    State.CALIBRATING: {State.MONITORING, State.STANDBY, State.FAULT},
    State.MONITORING: {State.DEGRADED, State.CALIBRATING, State.STANDBY, State.FAULT},
    State.DEGRADED: {State.MONITORING, State.CALIBRATING, State.STANDBY, State.FAULT},
    State.FAULT: {State.CALIBRATING, State.MONITORING, State.STANDBY},
}


class StateMachine:
    def __init__(self):
        self.state = State.BOOT
        self.reason = ""
        self.since = 0.0
        self.calibrated = False
        self.waiting = False  # no trip: STANDBY instead of CALIBRATING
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
    def self_test_done(self, t: float, ok: bool, reason: str = "", outputs_ok: bool = True,
                       wait: bool = False) -> None:
        """Start calibrating (wait: stand by for a trip), or fault. outputs_ok=False: the LED or buzzer failed."""
        self.waiting = wait
        self.outputs_broken = not outputs_ok
        ready = State.STANDBY if wait else State.CALIBRATING
        self.go(t, ready if ok else State.FAULT, reason or ("self-test passed" if ok else "self-test failed"))

    def begin_trip(self, t: float) -> bool:
        """Starts calibrating; False if the device is not ready or a trip is already running."""
        if self.state != State.STANDBY:
            return False
        self.waiting = False
        return self.go(t, State.CALIBRATING, "trip started")

    def end_trip(self, t: float) -> None:
        """Stops monitoring. A fault stays shown until the camera is back."""
        self.waiting, self.calibrated = True, False
        if self.state != State.FAULT:
            self.go(t, State.STANDBY, "trip ended")

    def calibration_done(self, t: float) -> None:
        self.calibrated = True
        self.go(t, State.MONITORING, "calibrated")

    def recalibrate(self, t: float, reason: str = "recalibrate") -> None:
        self.calibrated = False
        if self.outputs_broken or self.waiting:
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
        """Frames are back: continue, calibrate if that was not done yet, or stand by. Cannot clear a broken LED or buzzer."""
        if self.state == State.FAULT and not self.outputs_broken:
            self.go(t, State.STANDBY if self.waiting else State.MONITORING if self.calibrated else State.CALIBRATING,
                    "camera back")

    @property
    def runs_l2l3(self) -> bool:
        """L2/L3 also run during calibration."""
        return self.state in (State.CALIBRATING, State.MONITORING, State.DEGRADED)

    @property
    def runs_l1(self) -> bool:
        """L1 needs a finished calibration."""
        return self.state in (State.MONITORING, State.DEGRADED)
