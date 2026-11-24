"""Trip event log: one JSON object per line (JSONL), one file per trip, plus a summary at the end.

Why: evidence for the report (what fired, when, in which state), the input of the RL layer (feedback buttons and
alerts with the arm that produced them), and post-mortems. No image and no landmark is written: only decisions,
timings and the settings that produced them.

Records ("type"):
  trip_start   model version (rule.json sha256), alert parameters, active L1 arm
  state        state machine transition (from, to, reason)
  event        rule onsets of a frame (L1:<arm>, L2, L3, unresponsive, distraction, no_face, face_back, slow, ...)
  command      the output command changed kind (kind, led, pattern, message)
  user         driver action: mute, unmute, acknowledge, feedback (useful / false_alarm), recalibrate
  trip_end     summary: duration, time per state and command, counts per event, frame time median / p95
"""
from __future__ import annotations

import hashlib
import json
import time
from collections import Counter
from pathlib import Path

import numpy as np

from wakeguard import config as C

PARAMS = ("FPS", "CALIB_S", "CLOSURE_BLINK_DELTA", "CLOSURE_EAR_RATIO", "L1_WINDOW_S", "L1_DELTA", "L1_SHARE",
          "L1_REFRACTORY_S", "L2_CLOSED_S", "L3_CLOSED_S", "DISTRACT_YAW_DEG", "DISTRACT_PITCH_DOWN_DEG", "DISTRACT_S",
          "DISTRACTION_ALERTS", "NO_FACE_S", "CAMERA_STALL_S", "MIN_FPS")


def model_version(model_dir: Path = C.MODELS_DIR / "eye_gru_v3") -> str:
    p = Path(model_dir) / "rule.json"
    return hashlib.sha256(p.read_bytes()).hexdigest()[:12] if p.exists() else "unknown"


class EventLog:
    def __init__(self, path: Path | None = None, *, source: str = "live", active_arm: str = "A2"):
        if path is None:
            C.LOG_DIR.mkdir(parents=True, exist_ok=True)
            path = C.LOG_DIR / time.strftime("trip_%Y%m%d_%H%M%S.jsonl")
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        # line-buffered: each record reaches the OS at once, so a crash or power cut loses at most the current line
        self._f = open(self.path, "a", encoding="utf-8", buffering=1)
        self._last_kind: str | None = None
        self._last_state: str | None = None
        self._last_t: float | None = None
        self._t0: float | None = None
        self.state_s: Counter = Counter()
        self.kind_s: Counter = Counter()
        self.events: Counter = Counter()
        self.users: Counter = Counter()
        self.frame_ms: list[float] = []
        self._write({"type": "trip_start", "t": 0.0, "wall": time.strftime("%Y-%m-%dT%H:%M:%S"), "source": source,
                     "model": model_version(), "active_arm": active_arm,
                     "params": {k: getattr(C, k) for k in PARAMS}})

    def _write(self, rec: dict) -> None:
        self._f.write(json.dumps(rec, ensure_ascii=False) + "\n")

    def frame(self, out, frame_ms: float | None = None) -> None:
        """One processed frame (wakeguard.monitor.FrameOut). Writes only what changed."""
        t = round(out.t, 3)
        if self._t0 is None:
            self._t0 = out.t
        if self._last_t is not None:
            dt = min(out.t - self._last_t, 1.0)
            self.state_s[self._last_state] += dt
            self.kind_s[self._last_kind] += dt
        self._last_t = out.t
        if frame_ms is not None:
            self.frame_ms.append(frame_ms)
        if out.state != self._last_state:
            self._write({"type": "state", "t": t, "from": self._last_state, "to": out.state})
            self._last_state = out.state
        if out.onsets:
            self.events.update(out.onsets)
            rec = {"type": "event", "t": t, "events": out.onsets}
            if out.ema is not None:
                rec["ema"] = round(out.ema, 3)
            rec["l1_share"] = round(out.l1_share, 3)
            self._write(rec)
        c = out.command
        if c.kind != self._last_kind:
            self._write({"type": "command", "t": t, "kind": c.kind, "led": c.led, "pattern": c.pattern,
                         "mutable": c.mutable, "message": c.message})
            self._last_kind = c.kind

    def record(self, t: float, type_: str, **info) -> None:
        """Anything outside the per-frame path, e.g. a camera stall seen by the app loop."""
        self._write({"type": type_, "t": round(t, 3), **info})

    def user(self, t: float, action: str, **info) -> None:
        self.users[action] += 1
        self._write({"type": "user", "t": round(t, 3), "action": action, **info})

    def summary(self) -> dict:
        dur = (self._last_t - self._t0) if self._t0 is not None and self._last_t is not None else 0.0
        ms = np.array(self.frame_ms) if self.frame_ms else None
        return {"type": "trip_end", "duration_s": round(dur, 1),
                "state_s": {k: round(v, 1) for k, v in self.state_s.items()},
                "command_s": {k: round(v, 1) for k, v in self.kind_s.items()},
                "events": dict(self.events), "user": dict(self.users),
                "frame_ms_median": None if ms is None else round(float(np.median(ms)), 2),
                "frame_ms_p95": None if ms is None else round(float(np.percentile(ms, 95)), 2)}

    def close(self) -> dict:
        s = self.summary()
        self._write(s)
        self._f.close()
        return s
