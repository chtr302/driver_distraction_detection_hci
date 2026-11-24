"""WakeGuard product app: camera -> face -> Monitor (calibration, GRU, rules, state machine) -> LED / buzzer.

    python -m wakeguard.app                          # laptop webcam (dev), console status once per second
    python -m wakeguard.app --backend rpicam         # Pi camera
    python -m wakeguard.app --seconds 60 --show      # stop after 60 s, preview window with the status
    python -m wakeguard.app --video clip.mp4         # a recording played in real time (dev, demo fallback)
Dashboard: http://<host>:5051/ (wakeguard/web); --no-web to run without it.

Frames are processed at 12 fps (the GRU's training rate); extra camera frames are dropped. A camera that delivers
nothing for CAMERA_STALL_S puts the system in FAULT, which is announced (never a silent "awake").
Outputs: wakeguard/io/hal.Annunciator (one buzzer rhythm per layer, GPIO on the Pi, a recording mock elsewhere).
Self-test at boot: models load, the camera delivers a frame within 3 s, the LED/buzzer driver accepts commands.
"""
from __future__ import annotations

import argparse
import time

import numpy as np

from wakeguard import config as C
from wakeguard.events.log import EventLog
from wakeguard.io.hal import Annunciator
from wakeguard.monitor import FrameOut, Monitor
from wakeguard.web.state import Profiles, Shared
from wakeguard.vision.capture import apply_color_mode, open_source
from wakeguard.vision.face_onnx import FaceOnnx
from wakeguard.vision.features import face_inputs

def status_line(o: FrameOut, fps: float, ms: float) -> str:
    c = o.command
    ema = "  -  " if o.ema is None else f"{o.ema:+.2f}"
    return (f"[{o.t:7.1f}s] {o.state:11s} {c.kind:11s} face {'Y' if o.face else 'n'}  ema {ema}  "
            f"L1 {o.l1_share:4.0%}/{o.l1_threshold:.0%}  closed {o.closed_s:4.1f}s  away {'Y' if o.distracted else 'n'}  {fps:4.1f} fps {ms:5.1f} ms"
            + (f"  | {c.message}" if c.message else "") + (f"  events {o.onsets}" if o.onsets else ""))


class Driver:
    """Applies the dashboard's queued actions on the camera loop's thread (see wakeguard/web/state.py)."""

    def __init__(self, mon: Monitor, log: EventLog, profiles: Profiles, name: str, muted: bool):
        self.mon, self.log, self.profiles = mon, log, profiles
        self.muted = muted
        self.profile = profiles.load(name)
        profiles.save(self.profile)
        self.last_alert: dict | None = None  # most recent alert command, for feedback context (RL input)
        self._calibrated_logged = False

    def note_frame(self, o: FrameOut) -> None:
        if o.command.kind in ("drowsy", "microsleep", "sleep", "distracted") and (
                self.last_alert is None or self.last_alert["kind"] != o.command.kind or o.onsets):
            self.last_alert = {"kind": o.command.kind, "t": round(o.t, 2), "events": list(o.onsets)}
        if "calibrated" in o.onsets and self.mon.base is not None:
            self.profile["trips"] = int(self.profile.get("trips", 0)) + 1
            self.profile["last_baseline"] = [round(float(v), 5) for v in self.mon.base]
            self.profile["last_calibrated"] = time.strftime("%Y-%m-%dT%H:%M:%S")
            self.profiles.save(self.profile)

    def apply(self, t: float, act: dict) -> None:
        a = act["action"]
        if a == "mute":
            self.muted = True
        elif a == "unmute":
            self.muted = False
        elif a == "acknowledge":
            self.mon.rules.arbiter.acknowledge_l1()
        elif a == "recalibrate":
            self.mon.recalibrate(t)
        elif a == "select_profile":
            self.profile = self.profiles.load(act["name"])
            self.profiles.save(self.profile)
            self.mon.recalibrate(t)  # a new driver needs their own baseline and offset
        info = {k: v for k, v in act.items() if k != "action"}
        if a == "feedback":
            o = self.mon.rules
            info.update(last_alert=self.last_alert, arm=o.drowsy.active, ema=None if self.mon.alarm.s is None
                        else round(float(self.mon.alarm.s), 3), l1_share=round(o.drowsy.share, 3))
        self.log.user(t, a, profile=self.profile["name"], **info)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--backend", default="cv2", choices=["cv2", "rpicam", "picamera2", "video"])
    ap.add_argument("--video", help="play this file as the camera (sets --backend video)")
    ap.add_argument("--camera", type=int, default=C.CAMERA_INDEX)
    ap.add_argument("--color", default="gray3", help="gray3 (as the training data) or rgb")
    ap.add_argument("--seconds", type=float, default=0, help="stop after this many seconds (0 = until Ctrl+C)")
    ap.add_argument("--show", action="store_true", help="preview window (dev only)")
    ap.add_argument("--mute", action="store_true", help="start muted (L2/L3 and distraction still sound)")
    ap.add_argument("--profile", default=C.DEFAULT_PROFILE, help="driver profile name")
    ap.add_argument("--port", type=int, default=C.WEB_PORT)
    ap.add_argument("--host", default="0.0.0.0")
    ap.add_argument("--no-web", action="store_true")
    a = ap.parse_args()

    if a.video:
        a.backend = "video"
    cam = open_source(a.backend, index=a.camera, width=C.FRAME_WIDTH, height=C.FRAME_HEIGHT, path=a.video)
    face = FaceOnnx()
    mon = Monitor()
    t0 = time.monotonic()
    now = lambda: time.monotonic() - t0  # noqa: E731
    out = Annunciator()
    out.start(clock=now)
    log = EventLog(source=a.video or a.backend, active_arm=mon.rules.drowsy.active)
    shared, profiles = Shared(), Profiles()
    drv = Driver(mon, log, profiles, a.profile, a.mute)
    log.user(0.0, "select_profile", name=drv.profile["name"], profile=drv.profile["name"])
    if a.mute:
        log.user(0.0, "mute", profile=drv.profile["name"])
    if not a.no_web:
        from wakeguard.web.server import serve
        serve(shared, profiles, a.host, a.port)
        print(f"dashboard: http://{'localhost' if a.host == '0.0.0.0' else a.host}:{a.port}/", flush=True)

    cam.start()
    first = None
    while first is None and now() < 3.0:  # self-test: models loaded above; the camera must deliver a frame
        first = cam.read()
    io_ok = out.self_test(clock=now)
    reason = "" if first is not None and io_ok else ("no camera frame in 3 s" if first is None else "LED/buzzer driver")
    mon.start(now(), self_test_ok=first is not None and io_ok, reason=reason)
    print(f"self-test {'passed' if not reason else 'FAILED: ' + reason} (outputs: {type(out.driver).__name__}); "
          f"calibrating: look ahead, stay awake for {C.CALIB_S:.0f} s", flush=True)

    next_t, last_frame_t, last_print = now(), now(), -1.0
    stalled = False
    times: list[float] = []
    cv2 = None
    if a.show:
        import cv2
    try:
        while a.seconds <= 0 or now() < a.seconds:
            fr = cam.read()
            t = now()
            for act in shared.take_actions():
                drv.apply(t, act)
            if fr is None:
                if t - last_frame_t > C.CAMERA_STALL_S:
                    mon.sm.camera_stall(t)
                    cmd = mon.rules.arbiter.step(t, mon.sm.state)
                    out.update(t, cmd, drv.muted)
                    shared.publish_fault(t, cmd.message, drv.muted, drv.profile["name"])
                    if not stalled:
                        log.record(t, "fault", reason="camera stalled", message=cmd.message)
                        stalled = True
                    if t - last_print >= 1.0:
                        print(f"[{t:7.1f}s] FAULT: {cmd.message}", flush=True)
                        last_print = t
                    time.sleep(0.05)
                continue
            last_frame_t = t
            if stalled:
                log.record(t, "fault_end", reason="camera back")
                stalled = False
            mon.sm.camera_back(t)
            if t < next_t:
                continue
            next_t = max(next_t + 1.0 / C.FPS, t - 0.5)  # fell behind: resync instead of bursting
            p0 = time.perf_counter()
            img = apply_color_mode(fr.rgb, a.color)
            h, w = img.shape[:2]
            o = mon.step(t, face_inputs(face.detect(img)), w, h, muted=drv.muted)
            out.update(t, o.command, drv.muted)
            ms = (time.perf_counter() - p0) * 1000
            times.append(ms)
            log.frame(o, ms)
            drv.note_frame(o)
            shared.publish(o, fps=mon.rules.health.fps, ms=float(np.median(times[-24:])), muted=drv.muted,
                           profile=drv.profile["name"], calib_progress=mon.calibration_progress)
            if t - last_print >= 1.0 or o.onsets:
                print(status_line(o, mon.rules.health.fps, float(np.median(times[-24:]))), flush=True)
                last_print = t
            if cv2 is not None:
                bgr = cv2.cvtColor(fr.rgb, cv2.COLOR_RGB2BGR)
                col = {"green": (0, 170, 0), "blue": (255, 120, 0), "yellow": (0, 200, 255), "red": (0, 0, 255),
                       "white": (255, 255, 255)}[o.command.led]
                cv2.rectangle(bgr, (0, 0), (w, 40), col, -1)
                cv2.putText(bgr, f"{o.state} {o.command.kind}", (10, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 0), 2)
                cv2.imshow("WakeGuard", bgr)
                key = cv2.waitKey(1) & 0xFF
                if key == ord("q"):
                    break
                if key == ord("r"):
                    shared.post("recalibrate")
    except KeyboardInterrupt:
        pass
    finally:
        cam.stop()
        face.close()
        out.close()
        summary = log.close()
        print(f"event log: {log.path}  summary: {summary}", flush=True)
        if times:
            print(f"processed {len(times)} frames, median {np.median(times):.1f} ms, p95 {np.percentile(times, 95):.1f} ms;"
                  f" transitions {mon.sm.history}", flush=True)


if __name__ == "__main__":
    main()
