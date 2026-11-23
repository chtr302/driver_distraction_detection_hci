"""Collector engine: one capture loop for the app's lifetime, sessions recorded on top of it.

The loop owns the camera and the landmarker (T1). It labels each frame from the script runner
or an operator override, then hands the CSV line to the writer thread (T2). The web layer (T3)
only calls the command methods below, all guarded by one lock.
"""
from __future__ import annotations

import json
import math
import threading
import time
import traceback
from dataclasses import dataclass, field
from datetime import datetime, timedelta, timezone
from pathlib import Path

import cv2
import numpy as np

from lab.collect.cue import Cue
from lab.collect.power import PowerMonitor
from lab.collect.schema import LABELS, SPEC_VERSION, RowBuilder
from lab.collect.script import SCRIPT_ID, ScriptRunner
from lab.collect.video import VideoRecorder, find_encoder
from lab.collect.writer import SessionWriter, SubjectRegistry
from wakeguard.vision.capture import apply_color_mode, brightness
from wakeguard.vision.face_types import BLENDSHAPE_NAMES, open_face_pipeline

PRECHECK_S = 10.0
COUNTDOWN_S = 5.0
REST_S = 10.0
PRECHECK_MIN_FACE = 0.95
PRECHECK_BRIGHTNESS = (40.0, 220.0)
PRECHECK_MIN_FPS = 10.0
PREVIEW_EVERY = 2
# Recorded in meta.json only and unrecoverable later (no video), so the form has no silent default
REQUIRED_CHOICES = {"lighting": ("indoor", "day", "dusk", "night_ir"), "location": ("car", "indoor"),
                    "camera_position": ("dashboard", "visor", "other")}
FORM_KEPT = ("mode", "lighting", "location", "camera_position", "glasses", "focus_distance_cm", "ir_lamps")
SHUTDOWN_STATES = ("idle", "ready", "precheck_failed", "finished", "aborted")  # never while a session is recording
CAMERA_LOST_S = 3.0  # no frame for this long: live values cleared, a running session ends as "camera lost"
EYE_POINTS = [33, 160, 158, 133, 153, 144, 362, 385, 387, 263, 373, 380]
BLINK_IDX = [BLENDSHAPE_NAMES.index("eyeBlinkLeft"), BLENDSHAPE_NAMES.index("eyeBlinkRight")]
JAW_IDX = BLENDSHAPE_NAMES.index("jawOpen")


@dataclass
class Stats:
    frames: int = 0
    faces: int = 0
    first_ms: int | None = None
    last_ms: int = 0
    label_ms: dict = field(default_factory=dict)
    per_sec: dict = field(default_factory=dict)
    last_label: str | None = None

    def add(self, t_ms: int, found: bool, label: str) -> None:
        if self.last_label is not None:
            self.label_ms[self.last_label] = self.label_ms.get(self.last_label, 0) + (t_ms - self.last_ms)
        self.first_ms = t_ms if self.first_ms is None else self.first_ms
        self.frames += 1
        self.faces += int(found)
        self.last_ms, self.last_label = t_ms, label
        self.per_sec[t_ms // 1000] = self.per_sec.get(t_ms // 1000, 0) + 1

    def summary(self) -> dict:
        duration = (self.last_ms - (self.first_ms or 0)) / 1000
        full_secs = list(self.per_sec.values())[1:-1]  # drop partial first/last second
        return {
            "frames": self.frames,
            "duration_s": round(duration, 1),
            "fps_mean": round(self.frames / duration, 1) if duration > 0 else 0.0,
            "fps_min_1s": min(full_secs) if full_secs else None,
            "face_found_ratio": round(self.faces / self.frames, 3) if self.frames else 0.0,
            "seconds_per_label": {k: round(v / 1000, 1) for k, v in sorted(self.label_ms.items())},
        }


def _read_clock(form: dict) -> tuple[float, timezone | None, str]:
    """(seconds to add to the Pi clock, tz, source). The Pi has no RTC and no NTP on its own AP, so the browser is the reference."""
    try:
        epoch_s, tz_min = float(form["client_epoch_ms"]) / 1000, int(form["client_tz_offset_min"])
        if not math.isfinite(epoch_s):
            raise ValueError
        return epoch_s - time.time(), timezone(timedelta(minutes=tz_min)), "browser"
    except (KeyError, TypeError, ValueError, OverflowError):
        return 0.0, None, "pi"


class Collector:
    def __init__(self, source, color_mode: str, sessions_dir: Path, registry: SubjectRegistry,
                 cue: Cue, script_scale: float = 1.0, face_backend: str = "onnx",
                 power: PowerMonitor | None = None):
        self.source = source
        self.color_mode = color_mode
        self.sessions_dir = sessions_dir
        self.registry = registry
        self.cue = cue
        self.script_scale = script_scale
        self.last_form_path = registry.path.with_name("form_last.json")
        self.power = power or PowerMonitor()
        self.power.on_sample = self._on_power
        self.shutting_down: str | None = None  # None | "real" | "dry"
        self.landmarker = open_face_pipeline(face_backend)
        self._clock_s, self._clock_tz = 0.0, None
        self._lock = threading.Lock()
        self._jpeg: bytes | None = None
        self._live = {"fps": 0.0, "face": False, "blink": None, "jaw": None, "brightness": None}
        self._reset_session()
        self._stop = False
        self._thread = threading.Thread(target=self._loop, daemon=True)

    # ---------- lifecycle ----------
    def start(self) -> None:
        self.source.start()
        self.power.start()
        self._thread.start()

    def stop(self) -> None:
        self._stop = True
        self._thread.join(timeout=5)
        with self._lock:
            if self.writer is not None:
                self._end(complete=False, reason="app stopped")
        self.source.stop()
        self.power.stop()
        self.landmarker.close()

    def _reset_session(self) -> None:
        self.state = "idle"
        self.message = ""
        self.meta: dict | None = None
        self.writer: SessionWriter | None = None
        self.video: VideoRecorder | None = None
        self.runner: ScriptRunner | None = None
        self.rows = RowBuilder()
        self.stats = Stats()
        self.precheck = None
        self._phase_until_ms = 0
        self._t0_ns: int | None = None
        self._stage_index = 0
        self._stage_elapsed_ms = 0
        self._prev_t_ms: int | None = None
        self._last_step: tuple | None = None
        self._override: str | None = None
        self._markers: list[str] = []
        self._pc = None
        self._current: dict = {}
        self._abort_requested = False
        self._paused_from = "running"
        self._power_log = {"throttled_start": None, "undervolt_s": 0.0, "throttled_s": 0.0, "temp_max_c": None}

    def _on_power(self, p: dict) -> None:
        with self._lock:
            if self.writer is None:
                return
            log = self._power_log
            log["undervolt_s"] += self.power.poll_s if p["undervolt_now"] else 0.0
            log["throttled_s"] += self.power.poll_s if p["throttled_now"] else 0.0
            if p["temp_c"] is not None:
                log["temp_max_c"] = max(log["temp_max_c"] or 0.0, p["temp_c"])

    def begin_shutdown(self, how: str) -> None:
        with self._lock:
            if self.state not in SHUTDOWN_STATES:
                raise RuntimeError("Đang thu, kết thúc phiên trước khi tắt máy")
            self.shutting_down = how

    def _wall_clock(self) -> datetime:
        return datetime.fromtimestamp(time.time() + self._clock_s, self._clock_tz).astimezone(self._clock_tz)

    # ---------- commands (web thread) ----------
    def create_session(self, form: dict) -> None:
        with self._lock:
            if self.state not in ("idle", "finished", "aborted", "precheck_failed", "ready"):
                raise RuntimeError(f"busy: {self.state}")
            if self.shutting_down:
                raise RuntimeError("Máy đang tắt")
            if not form.get("consent"):
                raise ValueError("consent is required")
            mode = form.get("mode", "solo")
            if mode not in ("solo", "operator"):
                raise ValueError("mode must be solo or operator")
            for key, allowed in REQUIRED_CHOICES.items():
                if form.get(key) not in allowed:
                    raise ValueError(f"Chưa chọn {key}")
            record_video = bool(form.get("record_video"))
            encoder = find_encoder() if record_video else None
            if record_video and not form.get("video_consent"):
                raise ValueError("Cần người thu đồng ý ghi video khuôn mặt")
            if record_video and encoder is None:
                raise ValueError("Máy này không có bộ mã hóa video (ffmpeg)")
            self._encoder = encoder
            self.last_form_path.write_text(json.dumps({k: form.get(k) for k in FORM_KEPT}), encoding="utf-8")
            self._reset_session()
            subject_id = self.registry.id_for(form["name"])
            operator_id = self.registry.id_for(form["operator"]) if mode == "operator" and form.get("operator") else None
            self._clock_s, self._clock_tz, clock_source = _read_clock(form)
            session_id = f"{subject_id}_{self._wall_clock().strftime('%Y%m%d-%H%M%S')}"
            self.runner = ScriptRunner(mode, scale=self.script_scale)
            self.meta = {
                "spec_version": SPEC_VERSION,
                "tool_commit": _git_commit(),
                "subject_id": subject_id,
                "session_id": session_id,
                "mode": mode,
                "operator_id": operator_id,
                "script_id": SCRIPT_ID if self.script_scale == 1.0 else f"{SCRIPT_ID}-scaled-{self.script_scale}",
                "start_time": None,
                "clock": {"source": clock_source, "pi_offset_s": round(self._clock_s, 1)},
                "consent": True,
                "camera": {**self.source.info(), "color_mode": self.color_mode, "sensor": "ov5647",
                           "lens_fov_deg": 67, "ir_filter": form.get("ir_filter", "none"),
                           "focus_distance_cm": _num(form.get("focus_distance_cm"))},
                "face_pipeline": self.landmarker.info(),
                "environment": {"location": form.get("location"), "lighting": form.get("lighting"),
                                "ir_lamps": bool(form.get("ir_lamps")), "camera_position": form.get("camera_position")},
                "subject": {"glasses": form.get("glasses", "none")},
                "kss_before": _num(form.get("kss_before")),
                "kss_after": None,
                "video_saved": record_video,
                "video_consent": bool(form.get("video_consent")),
                "video": None,
                "notes": form.get("notes", ""),
                "completed": False,
                "end_reason": None,
                "precheck": None,
                "power": None,
                "stats": None,
            }
            self._begin_precheck()

    def rerun_precheck(self) -> None:
        with self._lock:
            if self.state not in ("precheck_failed", "ready"):
                raise RuntimeError(f"cannot precheck in state {self.state}")
            self._begin_precheck()

    def start_recording(self) -> None:
        with self._lock:
            if self.state != "ready":
                raise RuntimeError("precheck has not passed")
            self.writer = SessionWriter(self.sessions_dir, self.meta["subject_id"], self.meta["session_id"])
            if self.meta["video_saved"]:
                self.video = VideoRecorder(self.writer.dir / f"{self.meta['session_id']}.mp4", self._encoder)
            self.meta["start_time"] = self._wall_clock().isoformat(timespec="seconds")
            self._power_log["throttled_start"] = self.power.latest["raw"]
            self.writer.write_meta(self.meta)
            self._t0_ns = None
            self.state = "countdown"
            self._phase_until_ms = int(COUNTDOWN_S * 1000)

    def set_label(self, label: str | None) -> None:
        with self._lock:
            if self.meta is None or self.meta["mode"] != "operator":
                raise RuntimeError("labels can only be set in operator mode")
            if label is not None and label not in LABELS:
                raise ValueError(f"unknown label {label}")
            self._override = label

    def mark(self) -> None:
        with self._lock:
            if self.writer is not None:
                self._markers.append("mark")

    def pause(self) -> None:
        with self._lock:
            if self.state in ("running", "rest"):
                self._paused_from = self.state
                self.state = "paused"

    def resume(self) -> None:
        with self._lock:
            if self.state == "paused":
                self.state = self._paused_from

    def next_stage(self) -> None:
        with self._lock:
            if self.state == "rest":
                self._phase_until_ms = 0

    def finish_early(self) -> None:
        with self._lock:
            if self.writer is not None:
                self._end(complete=True, reason="finished early by operator")

    def abort(self) -> None:
        with self._lock:
            if self.writer is not None:
                self._markers.insert(0, "abort")
                self._abort_requested = True

    def set_kss_after(self, value) -> None:
        with self._lock:
            if self.meta is None or self.state not in ("finished", "aborted"):
                raise RuntimeError("no finished session")
            self.meta["kss_after"] = _num(value)
            self._write_meta_file()

    def new_session(self) -> None:
        with self._lock:
            if self.state in ("finished", "aborted", "precheck_failed", "ready"):
                self._reset_session()

    # ---------- status (web thread) ----------
    def status(self) -> dict:
        with self._lock:
            s = {"state": self.state, "message": self.message, "live": dict(self._live),
                 "cue_available": self.cue.available, "labels": list(LABELS[:-1]),
                 "power": dict(self.power.latest), "shutting_down": self.shutting_down,
                 "subjects": self.registry.names(), "precheck": self.precheck}
            if self.meta:
                s["session"] = {k: self.meta[k] for k in ("session_id", "subject_id", "mode", "script_id")}
            if self.runner:
                s["stages"] = [{"id": st.id, "title": st.title, "seconds": st.seconds} for st in self.runner.stages]
                s["stage_index"] = self._stage_index
            s.update(self._current)
            if self.writer is not None or self.state in ("finished", "aborted"):
                s["stats"] = self.stats.summary()
            if self.state in ("finished", "aborted") and self.meta:
                s["saved"] = self.meta.get("files")
            return s

    def latest_jpeg(self) -> bytes | None:
        return self._jpeg

    def _loop(self) -> None:
        """A dead capture thread looks like a frozen page while the Pi is fine, so any error restarts it."""
        while not self._stop:
            try:
                self._capture_loop()
            except Exception:
                traceback.print_exc()
                with self._lock:
                    if self.writer is not None:
                        self._end(complete=False, reason="internal error")
                time.sleep(0.5)

    def _capture_loop(self) -> None:
        last_fps_t, fps_frames, n = time.monotonic(), 0, 0
        last_frame_t = time.monotonic()
        while not self._stop:
            frame = self.source.read()
            if frame is None:
                gap = time.monotonic() - last_frame_t
                if gap >= CAMERA_LOST_S:
                    self._live.update(fps=0.0, face=False, blink=None, jaw=None, brightness=None)
                    with self._lock:
                        if self.writer is not None:
                            self._end(complete=False, reason="camera lost")
                continue
            last_frame_t = time.monotonic()
            n += 1
            fps_frames += 1
            if time.monotonic() - last_fps_t >= 1.0:
                self._live["fps"] = round(fps_frames / (time.monotonic() - last_fps_t), 1)
                last_fps_t, fps_frames = time.monotonic(), 0

            t = time.perf_counter()
            with self._lock:
                recording = self.writer is not None
                if recording and self._t0_ns is None:
                    self._t0_ns = frame.t_grab_ns
                t_ms = (frame.t_grab_ns - self._t0_ns) // 1_000_000 if recording else 0
            # real monotonic time (MediaPipe VIDEO mode needs it increasing), never the session-relative t_ms
            model_input = apply_color_mode(frame.rgb, self.color_mode)
            face = self.landmarker.detect(model_input, frame.t_grab_ns // 1_000_000)
            proc_ms = (time.perf_counter() - t) * 1000
            bright = brightness(frame.rgb)
            self._live.update(face=face.found, brightness=round(bright, 1),
                              blink=round(float(face.blendshapes[BLINK_IDX].mean()), 2) if face.found else None,
                              jaw=round(float(face.blendshapes[JAW_IDX]), 2) if face.found else None)

            with self._lock:
                if self.state == "precheck":
                    self._precheck_frame(frame.t_grab_ns, face.found, bright)
                elif recording and self.writer is not None:  # finish_early may have closed it during inference
                    if self.video is not None:
                        self.video.write(frame.rgb, self.stats.frames)
                    self._record_frame(t_ms, face, proc_ms, bright)

            if n % PREVIEW_EVERY == 0:
                self._push_preview(model_input, face)  # show what the model sees

    def _record_frame(self, t_ms: int, face, proc_ms: float, bright: float) -> None:
        dt = 0 if self._prev_t_ms is None else t_ms - self._prev_t_ms
        self._prev_t_ms = t_ms
        stage, label, src = "idle", "unlabeled", "script"
        cur = {"stage_title": None, "instruction": None, "label": "unlabeled", "label_src": "script",
               "remaining_s": None, "stage_progress": None}

        if self._abort_requested:
            marker = "abort"
            self.writer.write(self.rows.build(t_ms, face, stage, label, src, marker, proc_ms, bright))
            self.stats.add(t_ms, face.found, label)
            self._end(complete=False, reason="aborted by operator")
            return

        if self.state == "countdown":
            remaining = (self._phase_until_ms - t_ms) / 1000
            cur.update(instruction="Chuẩn bị, ngồi đúng vị trí", remaining_s=max(0.0, remaining))
            if remaining <= 0:
                self._enter_stage(0)
        elif self.state == "rest":
            remaining = (self._phase_until_ms - t_ms) / 1000
            nxt = self.runner.stages[self._stage_index]
            cur.update(instruction=f"Nghỉ. Tiếp theo: {nxt.title}", remaining_s=max(0.0, remaining))
            if remaining <= 0:
                self._enter_stage(self._stage_index)
        elif self.state == "paused":
            cur.update(instruction="Tạm dừng")
            if self._paused_from == "rest":
                self._phase_until_ms += dt  # rest countdown does not run while paused

        if self.state == "running":
            self._stage_elapsed_ms += dt
            pos = self.runner.position(self._stage_index, self._stage_elapsed_ms / 1000)
            if pos is None:
                self._markers.append("stage_end")
                self.cue.play("stage_end")
                self._override = None
                if self._stage_index + 1 >= len(self.runner.stages):
                    self.writer.write(self.rows.build(t_ms, face, "idle", "unlabeled", "script",
                                                      self._take_marker(), proc_ms, bright))
                    self.stats.add(t_ms, face.found, "unlabeled")
                    self._end(complete=True, reason="script completed")
                    return
                self._stage_index += 1
                self.state = "rest"
                self._phase_until_ms = t_ms + int(REST_S * self.script_scale * 1000)
                cur.update(instruction=f"Nghỉ. Tiếp theo: {self.runner.stages[self._stage_index].title}",
                           remaining_s=REST_S * self.script_scale)
            else:
                key = (pos.stage_index, pos.step_index)
                if key != self._last_step:
                    if self._last_step is not None and self._last_step[0] == pos.stage_index:
                        self._markers.append("cue")
                        self.cue.play("step")
                    self._last_step = key
                    self._override = None
                stage = pos.stage.id
                label, src = (self._override, "operator") if self._override else (pos.step.label, "script")
                cur.update(stage_title=pos.stage.title, instruction=pos.step.instruction, note=pos.step.note,
                           remaining_s=pos.step_remaining_s,
                           stage_progress=round(pos.stage_elapsed_s / pos.stage.seconds, 3))
        cur.update(label=label, label_src=src)
        self._current = cur
        self.writer.write(self.rows.build(t_ms, face, stage, label, src, self._take_marker(), proc_ms, bright))
        self.stats.add(t_ms, face.found, label)

    def _enter_stage(self, index: int) -> None:
        self._stage_index = index
        self._stage_elapsed_ms = 0
        self._last_step = None
        self._override = None
        self.state = "running"
        self._markers.insert(0, "stage_start")
        self.cue.play("step")

    def _take_marker(self) -> str:
        return self._markers.pop(0) if self._markers else ""

    def _end(self, complete: bool, reason: str) -> None:
        path = self.writer.close(complete=complete)
        if self.video is not None:
            self.meta["video"] = self.video.close()
            self.video = None
        self.meta.update(completed=complete and reason == "script completed", end_reason=reason,
                         stats=self.stats.summary(), power={**self._power_log, "throttled_end": self.power.latest["raw"]},
                         files={"csv": path.name, "meta": self.writer.meta_path.name})
        self._write_meta_file()
        self.writer = None
        self.state = "finished" if complete else "aborted"
        self.message = (f"Mất camera, đã lưu phần đã thu: {path.name}" if reason == "camera lost"
                        else f"Đã lưu {path.name}")
        self._current = {}
        self._abort_requested = False
        self.cue.play("session_end")

    def _write_meta_file(self) -> None:
        subject_dir = self.sessions_dir / self.meta["subject_id"]
        meta_path = subject_dir / f"{self.meta['session_id']}.meta.json"
        tmp = meta_path.with_suffix(".tmp")
        tmp.write_text(json.dumps(self.meta, ensure_ascii=False, indent=2), encoding="utf-8")
        tmp.replace(meta_path)

    # ---------- precheck ----------
    def _begin_precheck(self) -> None:
        self.state = "precheck"
        self.precheck = None
        self._pc = {"start_ns": None, "frames": 0, "faces": 0, "bright": []}

    def _precheck_frame(self, t_ns: int, found: bool, bright: float) -> None:
        pc = self._pc
        pc["start_ns"] = pc["start_ns"] or t_ns
        pc["frames"] += 1
        pc["faces"] += int(found)
        pc["bright"].append(bright)
        elapsed = (t_ns - pc["start_ns"]) / 1e9
        self._current = {"instruction": "Kiểm tra: ngồi đúng vị trí, nhìn thẳng", "remaining_s": max(0.0, PRECHECK_S - elapsed)}
        if elapsed < PRECHECK_S:
            return
        face = pc["faces"] / pc["frames"]
        b = float(np.mean(pc["bright"]))
        fps = pc["frames"] / elapsed
        checks = [
            {"name": "Thấy mặt", "value": f"{face:.0%}", "ok": face >= PRECHECK_MIN_FACE, "need": f">= {PRECHECK_MIN_FACE:.0%}"},
            {"name": "Độ sáng", "value": f"{b:.0f}", "ok": PRECHECK_BRIGHTNESS[0] <= b <= PRECHECK_BRIGHTNESS[1],
             "need": f"{PRECHECK_BRIGHTNESS[0]:.0f}–{PRECHECK_BRIGHTNESS[1]:.0f}"},
            {"name": "FPS", "value": f"{fps:.1f}", "ok": fps >= PRECHECK_MIN_FPS, "need": f">= {PRECHECK_MIN_FPS:.0f}"},
        ]
        p = self.power.latest
        if p["available"]:  # a sagging supply corrupts a whole session, so it blocks the start like a dark room does
            checks.append({"name": "Nguồn", "value": "đang yếu" if p["undervolt_now"] else "từng yếu" if p["undervolt_seen"] else "ổn",
                           "ok": not p["undervolt_now"], "need": "không yếu lúc này"})
        self.precheck = checks
        self.meta["precheck"] = {c["name"]: c["value"] for c in checks}
        self.state = "ready" if all(c["ok"] for c in checks) else "precheck_failed"
        self._current = {}

    # ---------- preview ----------
    def _push_preview(self, rgb: np.ndarray, face) -> None:
        bgr = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
        if face.found:
            h, w = bgr.shape[:2]
            for i in EYE_POINTS:
                x, y = face.landmarks[i, :2]
                cv2.circle(bgr, (int(x * w), int(y * h)), 2, (87, 119, 217), -1)
        bgr = cv2.flip(bgr, 1)  # mirror for the viewer only; recorded data is not flipped
        ok, buf = cv2.imencode(".jpg", bgr, [cv2.IMWRITE_JPEG_QUALITY, 75])
        if ok:
            self._jpeg = buf.tobytes()


def _num(value):
    try:
        return float(value) if value not in (None, "") else None
    except (TypeError, ValueError):
        return None


def _git_commit() -> str | None:
    import subprocess
    try:
        out = subprocess.run(["git", "rev-parse", "--short", "HEAD"], capture_output=True, text=True,
                             cwd=Path(__file__).resolve().parent, timeout=2)
        return out.stdout.strip() or None
    except Exception:
        return None
