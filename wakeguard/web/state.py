"""State shared between the camera loop and the web server.

Why a queue for actions: the engine (Monitor, Annunciator, EventLog) is touched by the camera loop only. Web
requests run on other threads, so they post actions here and the loop applies them on its next frame; no lock is
held across engine code, and every action is logged at the frame time it took effect.
"""
from __future__ import annotations

import json
import os
import re
import threading
import time
from collections import deque
from pathlib import Path

from wakeguard import config as C
from wakeguard.events import trips

# action -> the only extra fields it may carry. Why: the camera loop passes them on as keyword arguments; an
# unexpected key (e.g. "profile") once crashed it from a phone request (code review 2026-12-05).
ACTIONS = {"mute": set(), "unmute": set(), "acknowledge": set(), "recalibrate": set(), "end_trip": set(),
           "feedback": {"value"}, "select_profile": {"name"}, "review": {"trip_id", "alert_id", "value"},
           "set_rules": {"distraction_alert", "distraction_s", "yawn_count"}}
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
        self._published: float | None = None  # monotonic time of the last publish, for the device check
        self._outputs: tuple[str, str] = ("unknown", "Chưa tự kiểm tra")
        self._preview_asked: float | None = None   # monotonic time a phone last asked for the camera preview
        self._preview: tuple[float, bytes] | None = None

    # --- written by the camera loop ---------------------------------------------------------------------------
    @staticmethod
    def _trip_fields(trip: dict | None) -> dict:
        trip = trip or {}
        return {"trip_id": trip.get("trip_id"), "trip_elapsed_s": trip.get("elapsed_s"),
                "trip_counts": trip.get("counts")}

    def set_outputs(self, self_test_ok: bool, simulated: bool) -> None:
        if not self_test_ok:
            item = ("fail", "Mạch LED/còi không nhận lệnh")
        elif simulated:
            item = ("warn", "Chế độ mô phỏng: không có LED/còi thật")
        else:
            item = ("ok", "LED/còi nhận lệnh khi khởi động (hãy nhìn đèn, nghe còi)")
        with self._lock:
            self._outputs = item

    def publish(self, out, *, fps: float, ms: float, muted: bool, profile: str, calib_progress: float,
                trip: dict | None = None, learning: dict | None = None, settings: dict | None = None) -> None:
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
                "distracted": out.distracted, "yawns": getattr(out, "yawns", 0), "settings": settings,
                "fps": round(fps, 1), "ms": round(ms, 1), "muted": muted,
                "profile": profile, "calib_progress": round(calib_progress, 3),
                "calib_hint": out.calib_hint, "closure_weak": out.closure_weak,
                "calib_gates": getattr(out, "calib_gates", None),
                "calib_failed_reason": getattr(out, "calib_failed_reason", None), **self._trip_fields(trip),
                "learning": learning,
            }
            self._published = time.monotonic()
            self._cond.notify_all()

    def publish_fault(self, t: float, cmd, muted: bool, profile: str, trip: dict | None = None) -> None:
        """No frames from the camera. cmd is what the driver sees and hears: the fault, or an L3 that is still held."""
        with self._cond:
            self.seq += 1
            self._snap = {**self._snap, "seq": self.seq, "t": round(t, 2), "state": "FAULT", "kind": cmd.kind,
                          "led": cmd.led, "message": cmd.message, "mutable": cmd.mutable, "pattern": cmd.pattern,
                          "muted": muted, "profile": profile, "face": False,
                          **self._trip_fields(trip)}
            self._published = time.monotonic()
            self._cond.notify_all()

    PREVIEW_HOLD_S = 3.0   # keep making previews this long after the last request
    PREVIEW_MAX_AGE_S = 2.0  # an older preview is not served: the camera loop has stopped

    def preview_wanted(self) -> bool:
        with self._lock:
            return self._preview_asked is not None and time.monotonic() - self._preview_asked < self.PREVIEW_HOLD_S

    def set_preview(self, jpeg: bytes) -> None:
        with self._lock:
            self._preview = (time.monotonic(), jpeg)

    def take_actions(self) -> list[dict]:
        with self._lock:
            out = list(self._actions)
            self._actions.clear()
            return out

    # --- read / written by the web server ---------------------------------------------------------------------
    def post(self, action: str, **info) -> None:
        if action not in ACTIONS:
            raise ValueError(f"unknown action {action}")
        extra = set(info) - ACTIONS[action]
        if extra:
            raise ValueError(f"unexpected field(s) for {action}: {', '.join(sorted(extra))}")
        if action == "feedback" and info.get("value") not in FEEDBACK:
            raise ValueError("feedback value must be 'useful' or 'false_alarm'")
        if action == "select_profile" and not (isinstance(info.get("name"), str) and NAME_RE.match(info["name"])):
            raise ValueError("profile name: 1-32 letters, digits, space, . _ -")
        if action == "set_rules":
            if not info:
                raise ValueError("set_rules needs distraction_alert, distraction_s or yawn_count")
            if "distraction_alert" in info and not isinstance(info["distraction_alert"], bool):
                raise ValueError("distraction_alert must be true or false")
            d, y = info.get("distraction_s"), info.get("yawn_count")
            if "distraction_s" in info and (type(d) not in (int, float) or d not in C.DISTRACT_S_CHOICES):
                raise ValueError(f"distraction_s must be one of {list(C.DISTRACT_S_CHOICES)}")
            if "yawn_count" in info and (type(y) is not int or y not in C.YAWN_COUNT_CHOICES):
                raise ValueError(f"yawn_count must be one of {list(C.YAWN_COUNT_CHOICES)}")
        if action == "review":
            if info.get("value") not in trips.REVIEWS:
                raise ValueError("review value must be 'correct' or 'wrong'")
            if not isinstance(info.get("trip_id"), str) or type(info.get("alert_id")) is not int:
                raise ValueError("review needs trip_id and an integer alert_id")
        with self._lock:
            self._actions.append({"action": action, **info})

    def want_preview(self) -> bytes | None:
        """A phone asks for the camera picture: note it (the loop starts making them) and return the latest fresh one."""
        with self._lock:
            now = time.monotonic()
            self._preview_asked = now
            if self._preview is None or now - self._preview[0] > self.PREVIEW_MAX_AGE_S:
                return None
            return self._preview[1]

    def snapshot(self, with_history: bool = False) -> dict:
        with self._lock:
            s = dict(self._snap)
            if with_history:
                s["history"] = list(self._hist)
                s["events"] = list(self._events)
            return s

    def device(self) -> list[dict]:
        """Device check. "unknown" whenever nothing measures it: never a guessed "ok"."""
        with self._lock:
            snap, published, outputs = self._snap, self._published, self._outputs
        if published is None:
            camera = ("unknown", "Chưa có dữ liệu từ camera")
        elif snap.get("state") == "FAULT":
            camera = ("fail", (snap.get("kind") == "fault" and snap.get("message")) or "Camera không gửi hình")
        elif time.monotonic() - published > C.CAMERA_STALL_S:
            camera = ("unknown", "Không có dữ liệu mới từ camera")
        elif 0 < snap.get("fps", 0) < C.MIN_FPS:  # fps is 0 until the first measuring window is full
            camera = ("warn", f"Xử lý chậm: {snap['fps']} khung hình/giây")
        else:
            camera = ("ok", "Camera đang gửi hình")
        rows = [("camera", camera), ("outputs", outputs),
                ("ir_lamps", ("unknown", "Chưa có kết nối ESP32 để kiểm tra đèn")),
                ("power", ("unknown", "Chưa đo nguồn và nhiệt độ"))]
        return [{"id": i, "status": s, "detail": d} for i, (s, d) in rows]

    def wait(self, after_seq: int, timeout: float = 1.0) -> dict:
        with self._cond:
            self._cond.wait_for(lambda: self.seq > after_seq, timeout=timeout)
            return dict(self._snap)


class ProfileClash(ValueError):
    """Two names map to one file (spaces become "_"): the other driver's profile must not be touched."""


class Profiles:
    """Driver profiles: one JSON file per driver (name, created, trips, last baseline). Why: a car may have several
    drivers, and calibration, offsets and later the RL posterior belong to one person; the wrong profile could hide
    real drowsiness. Today the trip still calibrates on its own first 30 s; the profile names whose data it is."""

    def __init__(self, folder: Path = C.PROFILE_DIR):
        self.folder = Path(folder)
        try:
            self.folder.mkdir(parents=True, exist_ok=True)
        except OSError as e:  # the monitor runs without saved profiles
            print(f"profile folder {self.folder}: {e}", flush=True)

    def _path(self, name: str) -> Path:
        if not NAME_RE.match(name):
            raise ValueError("bad profile name")
        return self.folder / (re.sub(r"[^\w.-]", "_", name) + ".json")

    def list(self) -> list[str]:
        out = []
        for p in sorted(self.folder.glob("*.json")):
            try:
                prof = json.loads(p.read_text(encoding="utf-8"))
                if isinstance(prof, dict) and isinstance(prof.get("name"), str):
                    out.append(prof["name"])
            except (OSError, ValueError):
                continue
        return out

    def load(self, name: str) -> dict:
        """The driver's profile, or a new one.
        - Unreadable file (power cut while writing before saves were atomic, edited by hand): moved aside as
          *.corrupt-<time>[-n] and replaced; if even that fails, a new profile is used. It must never stop the monitor.
        - Readable file of another name ("An Nguyen" vs "An_Nguyen" share a file): ProfileClash, the file is left
          untouched (moving it aside lost that driver's trips and RL posterior, code review 2026-12-05)."""
        p = self._path(name)
        if not p.exists():
            return self._new(name)
        try:
            prof = json.loads(p.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            prof = None
        if isinstance(prof, dict) and isinstance(prof.get("name"), str):
            if prof["name"] == name:
                return prof
            raise ProfileClash(f"name {name!r} clashes with existing profile {prof['name']!r}")
        stamp = time.strftime("%Y%m%d_%H%M%S")
        aside = p
        for n in range(100):
            aside = p.with_name(f"{p.name}.corrupt-{stamp}" + (f"-{n}" if n else ""))
            if not aside.exists():
                break
        try:
            p.rename(aside)
            print(f"profile {name}: damaged file moved to {aside.name}, starting a new profile", flush=True)
        except OSError as e:
            print(f"profile {name}: damaged file could not be moved ({e}), starting a new profile", flush=True)
        return self._new(name)

    @staticmethod
    def _new(name: str) -> dict:
        return {"name": name, "created": time.strftime("%Y-%m-%dT%H:%M:%S"), "trips": 0}

    def save(self, prof: dict) -> None:
        """Atomic: write a temp file, then rename over the old one, so a power cut leaves the old or the new file."""
        p = self._path(prof["name"])
        tmp = p.with_name(p.name + ".tmp")
        with open(tmp, "w", encoding="utf-8") as f:
            f.write(json.dumps(prof, ensure_ascii=False, indent=1))
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmp, p)
