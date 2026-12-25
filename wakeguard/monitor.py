"""Per-frame engine: calibration -> features -> GRU -> rules -> one command. No camera, no GPIO, no clock: every
input comes with its timestamp, so the same code runs live (wakeguard/app.py) and on recordings (lab/eval/replay.py).

Rules: rule layers driven by (t, raw features, EMA). Kept separate from the model so the replay can feed
out-of-fold scores and check the rules against the numbers measured in lab/eval/alert_eval.
Monitor: Rules + trip-start calibration + GruAlarm. Calibration (until week 3's Face ID-style gates): the first
CALIB_S seconds, restarted if the face was seen in less than CALIB_MIN_FACE of the frames.
"""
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

FaceInputs = tuple  # (blend (8,), eye_xy (12, 2), tf (16,)) or None when no face


@dataclass
class FrameOut:
    t: float
    state: str
    face: bool
    closed: bool = False
    closed_s: float = 0.0
    z: float | None = None
    ema: float | None = None
    distracted: bool = False                            # head away (logged; alerts only if the driver chose so)
    yawns: int = 0                                      # yawns counted in the last YAWN_WINDOW_S
    yawn_alert_n: int = 0                               # on a yawn alert frame: the count that raised it
    distraction_s: float = 0.0                          # the driver's distraction time in use
    l1_share: float = 0.0
    l1_threshold: float = 0.0
    onsets: list[str] = field(default_factory=list)   # rule events of this frame, e.g. "L1:A2", "L2", "no_face"
    command: Command = field(default_factory=lambda: Command("calibrating", "blue"))  # Rules.step always sets it
    raw: np.ndarray | None = None
    calib_hint: str = ""                                # why the calibration started again, for the driver
    closure_weak: bool = False                          # baseline taken with half-closed lids: L2/L3 may miss


class Rules:
    def __init__(self, sm: StateMachine | None = None, active_arm: str | None = None):
        self.sm = sm or StateMachine()
        self.closure = ClosureTracker()
        self.micro = Microsleep()
        self.drowsy = Drowsiness(active=active_arm) if active_arm else Drowsiness()
        self.distraction = Distraction()
        self.distraction_alerts = C.DISTRACTION_ALERTS  # the driver's choice (app settings)
        self.yawn = Yawn()
        self.health = Health()
        self.arbiter = Arbiter()

    def set_baseline(self, base13: np.ndarray) -> None:
        self.closure.set_baseline_from_raw(base13)
        self.distraction.set_baseline_from_raw(base13)

    def new_driver(self) -> None:
        """Forget what the previous driver built up (L1 windows, refractory, soft messages, time looking away).
        L2/L3 stay as they are: they describe the eyes in front of the camera now."""
        self.drowsy = Drowsiness(active=self.drowsy.active)
        self.distraction = Distraction(self.distraction.need_s)  # the settings are the new driver's already
        self.yawn = Yawn(self.yawn.need)
        self.arbiter.acknowledge_l1()

    def step(self, t: float, raw13: np.ndarray | None, ema: float | None, muted: bool = False,
             jaw: float | None = None) -> FrameOut:
        """jaw: the jawOpen blendshape of this frame, None without a face (or from callers that do not have it)."""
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
                    ev.append("distraction_alert")  # it reached the driver; "distraction" alone is only logged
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
            no_face=self.health.no_face, slow=self.health.slow, muted=muted, yawn_onset=yawn_onset)
        out.command.events = list(ev)
        return out


class Monitor:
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
        self._open_eyes: tuple[np.ndarray, np.ndarray] | None = None  # (blink, EAR) kept across calibration retries
        self._reset_look()
        self.size = (C.FRAME_WIDTH, C.FRAME_HEIGHT)

    # --- life cycle ---------------------------------------------------------------------------------------------
    def start(self, t: float, self_test_ok: bool = True, reason: str = "") -> None:
        self.sm.go(t, State.SELF_TEST, "boot")
        self.sm.self_test_done(t, self_test_ok, reason)
        self._calib, self._calib_start = [], None

    def _reset_look(self) -> None:
        self._look_retries, self._calib_hint, self.closure_weak = 0, "", False

    def recalibrate(self, t: float, new_driver: bool = False) -> None:
        """Only when the driver is awake: a drowsy calibration hides the drowsiness."""
        if new_driver:
            self.rules.new_driver()
        self.sm.recalibrate(t)
        self._reset_look()
        self._calib, self._calib_start, self.stream, self.base, self._open_eyes = [], None, None, None, None
        self.alarm.reset()
        self.rules.closure.set_baseline(C.POP_BASE_BLINK, C.POP_BASE_EAR)

    @property
    def calibration_progress(self) -> float:
        if self._calib_start is None or not self._calib:
            return 0.0
        return min(1.0, (self._calib[-1][1] - self._calib_start) / C.CALIB_S)

    def _closed_share(self, raw: np.ndarray) -> float:
        """Share of the calibration's face frames with closed eyes, against this driver's own open eyes: the most
        open seen since calibration began, retries included (someone asleep through a whole retry has no open eyes in
        it). Not against the population: one awake driver of ours reads 97% closed that way and could never finish.
        Limit: eyes closed for nearly the whole first window leave nothing to compare with."""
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
        """The camera has sent nothing for blind_s: the command for the outputs. An L3 that was sounding goes on for
        L3_STALL_HOLD_S (a sleeping driver must not be left in silence), then the fault takes over."""
        self.sm.camera_stall(t)
        hold = self.rules.micro.level == 3 and blind_s < C.L3_STALL_HOLD_S
        return self.rules.arbiter.step(t, self.sm.state, l2l3_level=3 if hold else 0,
                                       unresponsive=hold and self.rules.micro.unresponsive)

    def _finish_calibration(self, t: float) -> list[str]:
        found = np.array([c[0] is not None for c in self._calib])
        if found.mean() < C.CALIB_MIN_FACE:
            self._calib, self._calib_start = [], None
            return ["calib_retry"]
        raw = np.stack([c[2] if c[2] is not None else np.zeros(13) for c in self._calib])
        if self._closed_share(raw[found]) > C.CALIB_MAX_CLOSED:
            self._calib, self._calib_start = [], None  # closed eyes as the baseline would switch L2/L3 off
            return ["calib_retry"]
        base = baseline(raw, found)
        # Lids half down (looking at a screen) as "open eyes" leave closed eyes too little room to be told apart.
        lids_down = max(base[BLINK_L], base[BLINK_R]) > C.CALIB_MAX_BASE_BLINK
        if lids_down and self._look_retries < C.CALIB_LOOK_RETRIES:
            self._look_retries += 1
            self._calib, self._calib_start, self._calib_hint = [], None, LOOK_AHEAD
            return ["calib_look_ahead"]
        self.base, self.closure_weak, self._calib_hint = base, bool(lids_down), ""  # never refused for ever
        w, h = self.size
        self.stream = EyeFeatureStream(self.base, w, h)
        self.alarm.reset()
        for inp, tm, _ in self._calib:  # the GRU takes its offsets from the same awake stretch (as in training)
            x = self.stream.step(*inp, found=True, t_ms=tm * 1000) if inp is not None else np.zeros(15, np.float32)
            self.alarm.step(x, inp is not None)
        self.rules.set_baseline(self.base)
        self._calib = []
        self.sm.calibration_done(t)
        return ["calibrated"] + (["closure_weak"] if self.closure_weak else [])

    # --- per frame ------------------------------------------------------------------------------------------------
    def step(self, t: float, inp: FaceInputs | None, width: int, height: int, muted: bool = False,
             jaw: float | None = None) -> FrameOut:
        self.size = (width, height)
        raw13 = None if inp is None else raw_features(inp[0][None], inp[1][None], inp[2][None], width, height)[0]
        extra = []
        z = ema = None
        if self.sm.state == State.CALIBRATING:
            if self._calib and t - self._calib[-1][1] > C.CAMERA_STALL_S:
                self._calib, self._calib_start = [], None  # the clock ran on without frames: start over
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
