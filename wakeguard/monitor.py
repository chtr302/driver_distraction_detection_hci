"""Handles one frame: calibration -> features -> GRU -> rules -> one command.
Uses no camera, GPIO or clock, so recordings run through the same code."""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from wakeguard import config as C
from wakeguard.rules.arbiter import Arbiter, Command
from wakeguard.rules.closure import BLINK_L, BLINK_R, EAR_L, EAR_R, ClosureTracker
from wakeguard.rules.distraction import Distraction
from wakeguard.rules.drowsiness import Drowsiness
from wakeguard.rules.health import Health
from wakeguard.rules.microsleep import Microsleep
from wakeguard.rules.yawn import Yawn
from wakeguard.state_machine import State, StateMachine
from wakeguard.vision.features import EyeFeatureStream, baseline, raw_features

LOOK_AHEAD = "Nhìn thẳng ra đường, đừng nhìn màn hình. Đang đo lại"

FaceInputs = tuple  # (blendshapes, eye points, head pose), None without a face


@dataclass
class FrameOut:
    """Everything known about one frame, for the outputs, log and web page."""
    t: float
    state: str
    face: bool
    closed: bool = False
    closed_s: float = 0.0
    z: float | None = None
    ema: float | None = None
    distracted: bool = False
    yawns: int = 0                                      # in the last YAWN_WINDOW_S
    yawn_alert_n: int = 0                               # count that raised the alert
    distraction_s: float = 0.0
    l1_share: float = 0.0
    l1_threshold: float = 0.0
    onsets: list[str] = field(default_factory=list)   # e.g. "L1:A2", "L2", "no_face"
    command: Command = field(default_factory=lambda: Command("calibrating", "blue"))
    raw: np.ndarray | None = None
    calib_hint: str = ""
    closure_weak: bool = False                          # lids were half down: L2/L3 may miss


class Rules:
    """All warning rules together."""
    def __init__(self, sm: StateMachine | None = None, active_arm: str | None = None):
        self.sm = sm or StateMachine()
        self.closure = ClosureTracker()
        self.micro = Microsleep()
        self.drowsy = Drowsiness(active=active_arm) if active_arm else Drowsiness()
        self.distraction = Distraction()
        self.distraction_alerts = C.DISTRACTION_ALERTS
        self.yawn = Yawn()
        self.health = Health()
        self.arbiter = Arbiter()
        self._seated: float | None = None  # when the driver sat down without starting a trip
        self._reminded = False

    def set_baseline(self, base13: np.ndarray) -> None:
        """Gives the rules this driver's normal eyes and head pose."""
        self.closure.set_baseline_from_raw(base13)
        self.distraction.set_baseline_from_raw(base13)

    def new_driver(self) -> None:
        """Clears what the previous driver built up; L2/L3 stay on."""
        self.drowsy = Drowsiness(active=self.drowsy.active)
        self.distraction = Distraction(self.distraction.need_s)
        self.yawn = Yawn(self.yawn.need)
        self.arbiter.acknowledge_l1()

    def fresh(self) -> None:
        """Nothing seen before counts any more (a trip starts or ends)."""
        self.new_driver()
        self.closure, self.micro, self.health = ClosureTracker(), Microsleep(), Health()
        self._seated, self._reminded = None, False

    def _remind_start(self, t: float, face: bool) -> bool:
        """True once when somebody has sat there for START_REMIND_S; again only after the seat was empty."""
        if self.sm.state != State.STANDBY or self.health.no_face:
            self._seated, self._reminded = None, False
        elif face and self._seated is None:
            self._seated = t
        if self._reminded or self._seated is None or t - self._seated < C.START_REMIND_S:
            return False
        self._reminded = True
        return True

    def step(self, t: float, raw13: np.ndarray | None, ema: float | None, muted: bool = False,
             jaw: float | None = None) -> FrameOut:
        """Runs every rule on one frame; the arbiter then picks one command."""
        face = raw13 is not None
        out = FrameOut(t=t, state=self.sm.state.value, face=face, raw=raw13, ema=ema)
        ev = out.onsets

        out.closed_s = self.closure.step(t, raw13)
        out.closed = self.closure.closed
        if self.sm.runs_l2l3:
            ev += self.micro.step(t, face, out.closed, out.closed_s)

        l1_onset = distracted = False
        yawn_onset = 0
        if self.sm.runs_l1:
            for arm, fired in self.drowsy.step(t, face, ema).items():
                if fired:
                    ev.append(f"L1:{arm}")
                    l1_onset |= arm == self.drowsy.active
            if self.distraction.step(t, raw13):
                ev.append("distraction")
                if self.distraction_alerts:
                    ev.append("distraction_alert")  # shown to the driver, not only logged
            out.distracted = self.distraction.active
            distracted = out.distracted and self.distraction_alerts
            y = self.yawn.step(t, jaw if face else None)
            ev += y
            if "yawn_alert" in y:
                yawn_onset = out.yawn_alert_n = self.yawn.alert_n
            out.yawns = self.yawn.count(t)
        out.distraction_s = self.distraction.need_s
        out.l1_share, out.l1_threshold = self.drowsy.share, self.drowsy.threshold

        h = self.health.step(t, face)
        ev += h
        if self.sm.calibrated:
            if self.health.no_face or self.health.slow:
                self.sm.degraded(t, "no face" if self.health.no_face else "slow")
            else:
                self.sm.recovered(t, "ok")
        out.state = self.sm.state.value
        out.command = self.arbiter.step(
            t, self.sm.state, l2l3_level=self.micro.level, unresponsive=self.micro.unresponsive,
            distracted=distracted, l1_onset=l1_onset, no_face_onset="no_face" in h,
            no_face=self.health.no_face, slow=self.health.slow, muted=muted, yawn_onset=yawn_onset,
            outputs_broken=self.sm.outputs_broken)
        if self._remind_start(t, face):
            out.command.chime = "notice"
            ev.append("start_reminder")
        out.command.events = list(ev)
        return out


class Monitor:
    """Calibration, GRU and rules for one driver."""
    def __init__(self, model_dir: str = str(C.MODELS_DIR / "eye_gru_v3"), alarm=None):
        if alarm is None:
            from wakeguard.model.gru_alarm import GruAlarm
            alarm = GruAlarm(model_dir)
        self.alarm = alarm
        self.rules = Rules()
        self.sm = self.rules.sm
        self.stream: EyeFeatureStream | None = None
        self.base: np.ndarray | None = None
        self._calib: list[tuple[FaceInputs | None, float, np.ndarray | None]] = []
        self._calib_start: float | None = None
        self._open_eyes: tuple[np.ndarray, np.ndarray] | None = None  # (blink, EAR)
        self._reset_look()
        self._l3_held = False  # L3 sounding while the camera is dead
        self.size = (C.FRAME_WIDTH, C.FRAME_HEIGHT)

    # --- life cycle ---
    def start(self, t: float, self_test_ok: bool = True, reason: str = "", outputs_ok: bool = True,
              wait: bool = False) -> None:
        """Enters calibration (wait: stands by for a trip), or fault if the self-test failed."""
        self.sm.go(t, State.SELF_TEST, "boot")
        self.sm.self_test_done(t, self_test_ok, reason, outputs_ok, wait)
        self._calib, self._calib_start = [], None

    def begin_trip(self, t: float) -> bool:
        """The driver starts a trip: calibration, then monitoring. False if not possible now."""
        if not self.sm.begin_trip(t):
            return False
        self.rules.fresh()
        self._forget()
        return True

    def end_trip(self, t: float) -> bool:
        """Stops monitoring. Refused while L2/L3 sounds: no button may silence it."""
        if self._l3_held if self.sm.state == State.FAULT else self.rules.micro.level > 0:
            return False
        self.sm.end_trip(t)
        self.rules.fresh()
        self._forget()
        return True

    def _reset_look(self) -> None:
        self._look_retries, self._calib_hint, self.closure_weak = 0, "", False

    def recalibrate(self, t: float, new_driver: bool = False) -> None:
        """Starts calibration again. The driver must be awake."""
        if new_driver:
            self.rules.new_driver()
        self.sm.recalibrate(t)
        self._forget()

    def _forget(self) -> None:
        """Drops the calibration and the GRU memory."""
        self._reset_look()
        self._calib, self._calib_start, self.stream, self.base, self._open_eyes = [], None, None, None, None
        self.alarm.reset()
        self.rules.closure.set_baseline(C.POP_BASE_BLINK, C.POP_BASE_EAR)

    @property
    def calibration_progress(self) -> float:
        """0 to 1."""
        if self._calib_start is None or not self._calib:
            return 0.0
        return min(1.0, (self._calib[-1][1] - self._calib_start) / C.CALIB_S)

    def _closed_share(self, raw: np.ndarray) -> float:
        """Share of calibration frames with closed eyes.
        Compared with this driver's own widest-open eyes, kept across retries."""
        lo, hi = C.CALIB_OPEN_PCT, 100 - C.CALIB_OPEN_PCT
        blink = np.percentile(raw[:, [BLINK_L, BLINK_R]], lo, axis=0)
        ear = np.percentile(raw[:, [EAR_L, EAR_R]], hi, axis=0)
        if self._open_eyes is not None:
            blink, ear = np.minimum(blink, self._open_eyes[0]), np.maximum(ear, self._open_eyes[1])
        self._open_eyes = blink, ear
        own = ClosureTracker()
        own.set_baseline(tuple(blink), tuple(ear))
        return float(np.mean([own.is_closed(r) for r in raw]))

    def stalled(self, t: float, blind_s: float) -> Command:
        """Command while the camera is silent: L3 keeps sounding for L3_STALL_HOLD_S, then fault."""
        self.sm.camera_stall(t)
        hold = self._l3_held = self.rules.micro.level == 3 and blind_s < C.L3_STALL_HOLD_S
        return self.rules.arbiter.step(t, self.sm.state, l2l3_level=3 if hold else 0,
                                       unresponsive=hold and self.rules.micro.unresponsive,
                                       outputs_broken=self.sm.outputs_broken)

    def _finish_calibration(self, t: float) -> list[str]:
        """Checks the 30 s of calibration and stores the driver's baseline.
        Retries when the face was missing, the eyes were closed or the driver looked down."""
        found = np.array([c[0] is not None for c in self._calib])
        if found.mean() < C.CALIB_MIN_FACE:
            self._calib, self._calib_start = [], None
            return ["calib_retry"]
        raw = np.stack([c[2] if c[2] is not None else np.zeros(13) for c in self._calib])
        if self._closed_share(raw[found]) > C.CALIB_MAX_CLOSED:
            self._calib, self._calib_start = [], None  # would disable L2/L3
            return ["calib_retry"]
        base = baseline(raw, found)
        # Lids half down: closed eyes would be hard to tell apart.
        lids_down = max(base[BLINK_L], base[BLINK_R]) > C.CALIB_MAX_BASE_BLINK
        if lids_down and self._look_retries < C.CALIB_LOOK_RETRIES:
            self._look_retries += 1
            self._calib, self._calib_start, self._calib_hint = [], None, LOOK_AHEAD
            return ["calib_look_ahead"]
        self.base, self.closure_weak, self._calib_hint = base, bool(lids_down), ""  # accept with a warning
        w, h = self.size
        self.stream = EyeFeatureStream(self.base, w, h)
        self.alarm.reset()
        for inp, tm, _ in self._calib:  # the GRU also needs this driver's offset
            x = self.stream.step(*inp, found=True, t_ms=tm * 1000) if inp is not None else np.zeros(15, np.float32)
            self.alarm.step(x, inp is not None)
        self.rules.set_baseline(self.base)
        self._calib = []
        self.sm.calibration_done(t)
        return ["calibrated"] + (["closure_weak"] if self.closure_weak else [])

    # --- per frame ---
    def step(self, t: float, inp: FaceInputs | None, width: int, height: int, muted: bool = False,
             jaw: float | None = None) -> FrameOut:
        """Processes one frame: calibrates first, then scores drowsiness and runs the rules."""
        self.size = (width, height)
        raw13 = None if inp is None else raw_features(inp[0][None], inp[1][None], inp[2][None], width, height)[0]
        extra = []
        z = ema = None
        if self.sm.state == State.CALIBRATING:
            if self._calib and t - self._calib[-1][1] > C.CAMERA_STALL_S:
                self._calib, self._calib_start = [], None  # no frames for a while: start over
            if self._calib_start is None:
                self._calib_start = t
            self._calib.append((inp, t, raw13))
            if t - self._calib_start >= C.CALIB_S:
                extra += self._finish_calibration(t)
        elif self.stream is not None and self.sm.state in (State.MONITORING, State.DEGRADED):
            x = self.stream.step(*inp, found=True, t_ms=t * 1000) if inp is not None else np.zeros(15, np.float32)
            self.alarm.step(x, inp is not None)
            z, ema = self.alarm.last_z, self.alarm.s
        out = self.rules.step(t, raw13, ema, muted, jaw=jaw)
        out.z = z if inp is not None else None
        out.onsets[:0] = extra
        out.command.events[:0] = extra
        out.calib_hint, out.closure_weak = self._calib_hint, self.closure_weak
        if self._calib_hint and out.command.kind == "calibrating":
            out.command.message = self._calib_hint
        return out
