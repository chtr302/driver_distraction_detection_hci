"""Data shared by the camera loop and the web server.
Web requests only queue actions; the camera loop carries them out on its next frame."""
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
from wakeguard.events.photos import Photos

# action -> extra fields it may carry
ACTIONS = {"mute": set(), "unmute": set(), "acknowledge": set(), "recalibrate": set(), "start_trip": set(), "end_trip": set(),
           "feedback": {"value"}, "select_profile": {"name"}, "review": {"trip_id", "alert_id", "value"},
           "set_rules": {"distraction_alert", "distraction_s", "yawn_count"}}
FEEDBACK = {"useful", "false_alarm"}
NAME_RE = re.compile(r"^[\w .-]{1,32}$", re.UNICODE)


class Shared:
    """Latest status, waiting actions and preview image."""
    def __init__(self, history_s: float = 60.0):
        self._lock = threading.Lock()
        self._cond = threading.Condition(self._lock)
        self._actions: deque[dict] = deque()
        self._snap: dict = {"state": "BOOT", "seq": 0}
        self._hist: deque[tuple[float, float | None, float]] = deque(maxlen=int(history_s * C.FPS))
        self._events: deque[dict] = deque(maxlen=30)
        self.photos = Photos()
        self.seq = 0
        self._published: float | None = None
        self._camera_stopped = False
        self._outputs: tuple[str, str] = ("unknown", "Chưa tự kiểm tra")
        self._power: tuple[float, str, str] | None = None  # (time, status, text)
        self._preview_asked: float | None = None
        self._preview: tuple[float, bytes] | None = None

    # --- called by the camera loop ---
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

    POWER_MAX_AGE_S = 15.0  # seconds; an older reading is not shown

    def set_power(self, status: str, detail: str) -> None:
        with self._lock:
            self._power = (time.monotonic(), status, detail)

    def publish(self, out, *, fps: float, ms: float, muted: bool, profile: str, calib_progress: float,
                trip: dict | None = None, learning: dict | None = None, settings: dict | None = None,
                new_driver: bool = False) -> None:
        """The camera loop stores the status of this frame."""
        self._camera_stopped = False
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
                "profile": profile, "new_driver": new_driver, "calib_progress": round(calib_progress, 3),
                "calib_hint": out.calib_hint, "closure_weak": out.closure_weak,
                "calib_gates": getattr(out, "calib_gates", None),
                "calib_failed_reason": getattr(out, "calib_failed_reason", None), **self._trip_fields(trip),
                "learning": learning,
            }
            self._published = time.monotonic()
            self._cond.notify_all()

    def publish_fault(self, t: float, cmd, muted: bool, profile: str, trip: dict | None = None) -> None:
        """Status while the camera sends nothing."""
        self._camera_stopped = True
        with self._cond:
            self.seq += 1
            self._snap = {**self._snap, "seq": self.seq, "t": round(t, 2), "state": "FAULT", "kind": cmd.kind,
                          "led": cmd.led, "message": cmd.message, "mutable": cmd.mutable, "pattern": cmd.pattern,
                          "muted": muted, "profile": profile, "face": False,
                          **self._trip_fields(trip)}
            self._published = time.monotonic()
            self._cond.notify_all()

    PREVIEW_HOLD_S = 3.0   # seconds after the last request
    PREVIEW_MAX_AGE_S = 2.0  # seconds; older pictures are not shown

    def preview_wanted(self) -> bool:
        """Did a phone ask for the picture in the last few seconds?"""
        with self._lock:
            return self._preview_asked is not None and time.monotonic() - self._preview_asked < self.PREVIEW_HOLD_S

    def set_preview(self, jpeg: bytes) -> None:
        with self._lock:
            self._preview = (time.monotonic(), jpeg)

    def take_actions(self) -> list[dict]:
        """Hands all waiting actions to the camera loop."""
        with self._lock:
            out = list(self._actions)
            self._actions.clear()
            return out

    # --- called by the web server ---
    def post(self, action: str, **info) -> None:
        """Checks an action from the web and queues it."""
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
        """Asks for a preview and returns the latest fresh one."""
        with self._lock:
            now = time.monotonic()
            self._preview_asked = now
            if self._preview is None or now - self._preview[0] > self.PREVIEW_MAX_AGE_S:
                return None
            return self._preview[1]

    def snapshot(self, with_history: bool = False) -> dict:
        """A copy of the latest status."""
        with self._lock:
            s = dict(self._snap)
            if with_history:
                s["history"] = list(self._hist)
                s["events"] = list(self._events)
            return s

    def device(self) -> list[dict]:
        """Device check; "unknown" for anything not measured."""
        with self._lock:
            snap, published, outputs, power = self._snap, self._published, self._outputs, self._power
        if published is None:
            camera = ("unknown", "Chưa có dữ liệu từ camera")
        elif self._camera_stopped:
            camera = ("fail", (snap.get("kind") == "fault" and snap.get("message")) or "Camera không gửi hình")
        elif time.monotonic() - published > C.CAMERA_STALL_S:
            camera = ("unknown", "Không có dữ liệu mới từ camera")
        elif 0 < snap.get("fps", 0) < C.MIN_FPS:  # 0 = not measured yet
            camera = ("warn", f"Xử lý chậm: {snap['fps']} khung hình/giây")
        else:
            camera = ("ok", "Camera đang gửi hình")
        fresh = power is not None and time.monotonic() - power[0] <= self.POWER_MAX_AGE_S
        rows = [("camera", camera), ("outputs", outputs),
                ("ir_lamps", ("unknown", "Chưa có kết nối ESP32 để kiểm tra đèn")),
                ("power", power[1:] if power and fresh else ("unknown", "Chưa đo được nguồn và nhiệt độ"))]
        return [{"id": i, "status": s, "detail": d} for i, (s, d) in rows]

    def wait(self, after_seq: int, timeout: float = 1.0) -> dict:
        """Waits for a status newer than after_seq."""
        with self._cond:
            self._cond.wait_for(lambda: self.seq > after_seq, timeout=timeout)
            return dict(self._snap)


class ProfileClash(ValueError):
    """Two driver names would share one file."""


class Profiles:
    """Driver profiles, one JSON file each."""

    def __init__(self, folder: Path = C.PROFILE_DIR):
        self.folder = Path(folder)
        try:
            self.folder.mkdir(parents=True, exist_ok=True)
        except OSError as e:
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

    def clash(self, name: str) -> str | None:
        """Another driver whose profile uses the same file as this name, if any."""
        try:
            prof = json.loads(self._path(name).read_text(encoding="utf-8"))
        except (OSError, ValueError):
            return None
        other = prof.get("name") if isinstance(prof, dict) else None
        return other if isinstance(other, str) and other != name else None

    def load(self, name: str) -> dict:
        """The driver's profile, or a new one. A damaged file is set aside, not deleted.
        Raises ProfileClash if the file belongs to another name."""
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
        """Writes a temp file, then renames it, so a power cut cannot leave half a file."""
        p = self._path(prof["name"])
        tmp = p.with_name(p.name + ".tmp")
        with open(tmp, "w", encoding="utf-8") as f:
            f.write(json.dumps(prof, ensure_ascii=False, indent=1))
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmp, p)
