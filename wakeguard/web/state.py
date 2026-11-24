"""State shared between the camera loop and the web server.

Why a queue for actions: the engine (Monitor, Annunciator, EventLog) is touched by the camera loop only. Web
requests run on other threads, so they post actions here and the loop applies them on its next frame; no lock is
held across engine code, and every action is logged at the frame time it took effect.
"""
from __future__ import annotations

import json
import re
import threading
import time
from collections import deque
from pathlib import Path

from wakeguard import config as C

ACTIONS = {"mute", "unmute", "acknowledge", "feedback", "recalibrate", "select_profile"}
FEEDBACK = {"useful", "false_alarm"}
NAME_RE = re.compile(r"^[\w .-]{1,32}$", re.UNICODE)


class Shared:
    def __init__(self, history_s: float = 60.0):
        self._lock = threading.Lock()
        self._cond = threading.Condition(self._lock)
        self._actions: deque[dict] = deque()
        self._snap: dict = {"state": "BOOT", "seq": 0}
        self._hist: deque[tuple[float, float | None, float]] = deque(maxlen=int(history_s * C.FPS))
        self._events: deque[dict] = deque(maxlen=30)
        self.seq = 0

    # --- written by the camera loop ---------------------------------------------------------------------------
    def publish(self, out, *, fps: float, ms: float, muted: bool, profile: str, calib_progress: float) -> None:
        c = out.command
        with self._cond:
            self.seq += 1
            self._hist.append((round(out.t, 2), None if out.ema is None else round(out.ema, 3), round(out.l1_share, 3)))
            for e in out.onsets:
                self._events.append({"t": round(out.t, 1), "event": e})
            self._snap = {
                "seq": self.seq, "t": round(out.t, 2), "wall": time.strftime("%H:%M:%S"), "state": out.state,
                "kind": c.kind, "led": c.led, "message": c.message, "mutable": c.mutable, "pattern": c.pattern,
                "face": out.face, "closed_s": round(out.closed_s, 2),
                "ema": None if out.ema is None else round(out.ema, 3), "delta": C.L1_DELTA,
                "l1_share": round(out.l1_share, 3), "l1_threshold": out.l1_threshold,
                "distracted": out.distracted, "fps": round(fps, 1), "ms": round(ms, 1), "muted": muted,
                "profile": profile, "calib_progress": round(calib_progress, 3),
            }
            self._cond.notify_all()

    def publish_fault(self, t: float, message: str, muted: bool, profile: str) -> None:
        with self._cond:
            self.seq += 1
            self._snap = {**self._snap, "seq": self.seq, "t": round(t, 2), "state": "FAULT", "kind": "fault",
                          "led": "white", "message": message, "muted": muted, "profile": profile, "face": False}
            self._cond.notify_all()

    def take_actions(self) -> list[dict]:
        with self._lock:
            out = list(self._actions)
            self._actions.clear()
            return out

    # --- read / written by the web server ---------------------------------------------------------------------
    def post(self, action: str, **info) -> None:
        if action not in ACTIONS:
            raise ValueError(f"unknown action {action}")
        if action == "feedback" and info.get("value") not in FEEDBACK:
            raise ValueError("feedback value must be 'useful' or 'false_alarm'")
        if action == "select_profile" and not NAME_RE.match(str(info.get("name", ""))):
            raise ValueError("profile name: 1-32 letters, digits, space, . _ -")
        with self._lock:
            self._actions.append({"action": action, **info})

    def snapshot(self, with_history: bool = False) -> dict:
        with self._lock:
            s = dict(self._snap)
            if with_history:
                s["history"] = list(self._hist)
                s["events"] = list(self._events)
            return s

    def wait(self, after_seq: int, timeout: float = 1.0) -> dict:
        with self._cond:
            self._cond.wait_for(lambda: self.seq > after_seq, timeout=timeout)
            return dict(self._snap)


class Profiles:
    """Driver profiles: one JSON file per driver (name, created, trips, last baseline). Why: a car may have several
    drivers, and calibration, offsets and later the RL posterior belong to one person; the wrong profile could hide
    real drowsiness. Today the trip still calibrates on its own first 30 s; the profile names whose data it is."""

    def __init__(self, folder: Path = C.PROFILE_DIR):
        self.folder = Path(folder)
        self.folder.mkdir(parents=True, exist_ok=True)

    def _path(self, name: str) -> Path:
        if not NAME_RE.match(name):
            raise ValueError("bad profile name")
        return self.folder / (re.sub(r"[^\w.-]", "_", name) + ".json")

    def list(self) -> list[str]:
        out = []
        for p in sorted(self.folder.glob("*.json")):
            try:
                out.append(json.loads(p.read_text(encoding="utf-8"))["name"])
            except (ValueError, KeyError):
                continue
        return out

    def load(self, name: str) -> dict:
        p = self._path(name)
        if p.exists():
            return json.loads(p.read_text(encoding="utf-8"))
        return {"name": name, "created": time.strftime("%Y-%m-%dT%H:%M:%S"), "trips": 0}

    def save(self, prof: dict) -> None:
        self._path(prof["name"]).write_text(json.dumps(prof, ensure_ascii=False, indent=1), encoding="utf-8")
