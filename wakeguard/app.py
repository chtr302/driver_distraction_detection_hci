"""Main program: camera -> face -> Monitor -> LED, buzzer and web page."""
from __future__ import annotations

import argparse
import signal
import time

import numpy as np

from wakeguard import config as C
from wakeguard.console import say
from wakeguard.driver import Driver
from wakeguard.io import power
from wakeguard.io.hal import Annunciator, MockDriver
from wakeguard.monitor import FrameOut, Monitor
from wakeguard.recorder import Recorder
from wakeguard.web.state import Profiles, Shared
from wakeguard.vision.capture import Frame, apply_color_mode, open_source
from wakeguard.vision.face_onnx import FaceOnnx
from wakeguard.vision.face_types import FaceResult
from wakeguard.web import preview
from wakeguard.vision.features import face_inputs, jaw_open


def rotate_frame(rgb: np.ndarray, degrees: int) -> np.ndarray:
    """Rotates the image clockwise by a multiple of 90 degrees."""
    return rgb if degrees % 360 == 0 else np.ascontiguousarray(np.rot90(rgb, k=-(degrees // 90)))


def status_line(o: FrameOut, fps: float, ms: float) -> str:
    """One line of status for the terminal."""
    c = o.command
    ema = "  -  " if o.ema is None else f"{o.ema:+.2f}"
    return (f"[{o.t:7.1f}s] {o.state:11s} {c.kind:11s} face {'Y' if o.face else 'n'}  ema {ema}  "
            f"L1 {o.l1_share:4.0%}/{o.l1_threshold:.0%}  closed {o.closed_s:4.1f}s  away {'Y' if o.distracted else 'n'}  {fps:4.1f} fps {ms:5.1f} ms"
            + (f"  | {c.message}" if c.message else "") + (f"  events {o.onsets}" if o.onsets else ""))


def parse_args() -> argparse.Namespace:
    """Command line options."""
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--backend", default="cv2", choices=["cv2", "rpicam", "picamera2", "video"])
    ap.add_argument("--video", help="play this file as the camera (sets --backend video)")
    ap.add_argument("--camera", type=int, default=C.CAMERA_INDEX)
    ap.add_argument("--color", default="gray3", help="gray3 (as the training data) or rgb")
    ap.add_argument("--record", metavar="FILE.avi",
                    help="test/demo only: save the processed camera view with the alert status burnt in "
                         "(writes images to disk; off by default)")
    ap.add_argument("--record-raw", metavar="FILE.avi",
                    help="test/dev only: also save the raw frames the models see (no overlay, full size), to replay "
                         "the engine later; writes images to disk")
    ap.add_argument("--rotate", type=int, default=0, choices=[0, 90, 180, 270],
                    help="clockwise rotation applied to every frame, for a camera mounted sideways or upside down "
                         "(the models expect an upright face)")
    ap.add_argument("--seconds", type=float, default=0, help="stop after this many seconds (0 = until Ctrl+C)")
    ap.add_argument("--start-trip", action="store_true",
                    help="monitor at once, without waiting for the button (always so with --no-web)")
    ap.add_argument("--show", action="store_true", help="preview window (dev only)")
    ap.add_argument("--mute", action="store_true", help="start muted (L2/L3 and distraction still sound)")
    ap.add_argument("--profile", default=C.DEFAULT_PROFILE, help="driver profile name")
    ap.add_argument("--port", type=int, default=C.WEB_PORT)
    ap.add_argument("--host", default="0.0.0.0")
    ap.add_argument("--no-web", action="store_true")
    a = ap.parse_args()
    if a.video:
        a.backend = "video"
    return a


class App:
    """The running program: owns the camera, the face model, the Monitor, the outputs and the driver."""

    def __init__(self, a: argparse.Namespace):
        self.a = a
        self.cam = open_source(a.backend, index=a.camera, width=C.FRAME_WIDTH, height=C.FRAME_HEIGHT, path=a.video)
        self.face = FaceOnnx(threads=C.FACE_THREADS)
        self.mon = Monitor()
        self.t0 = time.monotonic()
        self.drv: Driver | None = None
        self.rec: Recorder | None = None   # --record
        self.raw: Recorder | None = None   # --record-raw
        self.times: list[float] = []       # processing time of each frame, ms
        self.stalled = False
        self.quit = False
        self.last_print = self.last_preview = -1.0
        catch_stop_signals()  # before the outputs start, so every exit goes through close()
        self.out = Annunciator()
        self.out.start(clock=self.now)

    def now(self) -> float:
        """Seconds since the program started."""
        return time.monotonic() - self.t0

    def run(self) -> None:
        """Start, self-test, then one frame after another until stopped. The outputs are always switched off."""
        try:
            drv = self.start()
            self.self_test()
            self.next_t = self.last_frame_t = self.now()
            while not self.quit and (self.a.seconds <= 0 or self.now() < self.a.seconds):
                fr = self.cam.read()
                t = self.now()
                self.apply_actions(t, drv)
                if fr is None:
                    self.on_no_frame(t, drv)
                else:
                    self.on_frame(t, fr, drv)
        except KeyboardInterrupt:
            pass
        finally:
            self.close()

    # --- start ---
    def start(self) -> Driver:
        """Opens the recordings, the driver's profile, the web page and the camera."""
        a = self.a
        self.shared, profiles = Shared(), Profiles()
        if a.record:
            self.rec = Recorder(a.record, fps=C.FPS)
            say(f"recording to {self.rec.path} (test/demo only)")
        if a.record_raw:
            self.raw = Recorder(a.record_raw, fps=C.FPS, overlay=False, quality=90, backlog=6)
            say(f"recording raw frames to {self.raw.path} (test/dev only)")
        self.drv = Driver(self.mon, profiles, a.profile, a.mute, source=a.video or a.backend,
                          photos=self.shared.photos)
        if not a.no_web:
            from wakeguard.web.server import serve
            serve(self.shared, profiles, a.host, a.port)
            power.watch(self.shared.set_power)
            say(f"dashboard: http://{'localhost' if a.host == '0.0.0.0' else a.host}:{a.port}/")
        self.cam.start()
        return self.drv

    def self_test(self) -> None:
        """The camera must send a frame within 3 s and the LED/buzzer must accept commands."""
        first = None
        while first is None and self.now() < 3.0:
            first = self.cam.read()
        io_ok = self.out.self_test(clock=self.now)
        reason = "no camera frame in 3 s" if first is None else "" if io_ok else "LED/buzzer driver"
        self.shared.set_outputs(io_ok, simulated=isinstance(self.out.driver, MockDriver))
        wait = not (self.a.start_trip or self.a.no_web)  # without the web page there is no start button
        self.mon.start(self.now(), self_test_ok=not reason, reason=reason, outputs_ok=io_ok, wait=wait)
        say(f"self-test {'passed' if not reason else 'FAILED: ' + reason} (outputs: {type(self.out.driver).__name__}); "
            + ("ready, waiting for the start of a trip" if wait else
               f"calibrating: look ahead, stay awake for {C.CALIB_S:.0f} s"))

    # --- every turn of the loop ---
    def apply_actions(self, t: float, drv: Driver) -> None:
        """Carries out the buttons pressed on the web page."""
        for act in self.shared.take_actions():
            try:
                drv.apply(t, act)
            except Exception as e:  # noqa: BLE001
                say(f"action {act.get('action')} failed: {type(e).__name__}: {e}")

    def on_no_frame(self, t: float, drv: Driver) -> None:
        """The camera sent nothing: after CAMERA_STALL_S, announce a fault (or keep a sounding L3)."""
        blind_s = t - self.last_frame_t
        if blind_s <= C.CAMERA_STALL_S:
            return
        cmd = self.mon.stalled(t, blind_s)
        self.out.update(t, cmd, drv.muted)
        self.shared.publish_fault(t, cmd, drv.muted, drv.profile["name"], trip=drv.trip_status(t))
        if not self.stalled:
            drv.record(t, "fault", reason="camera stalled", message=cmd.message)
            self.stalled = True
        if t - self.last_print >= 1.0:
            say(f"[{t:7.1f}s] FAULT: {cmd.message}")
            self.last_print = t
        time.sleep(0.05)

    def on_frame(self, t: float, fr: Frame, drv: Driver) -> None:
        """One camera frame: face -> rules -> LED and buzzer, then recording, log and web page."""
        self.last_frame_t = t
        if self.stalled:
            drv.record(t, "fault_end", reason="camera back")
            self.stalled = False
        self.mon.sm.camera_back(t)
        if t < self.next_t:  # the camera is faster than 12 fps: skip this frame
            return
        self.next_t = max(self.next_t + 1.0 / C.FPS, t - 0.5)  # after a delay, do not rush to catch up

        p0 = time.perf_counter()
        img = apply_color_mode(rotate_frame(fr.rgb, self.a.rotate), self.a.color)
        h, w = img.shape[:2]
        res = self.face.detect(img)
        o = self.mon.step(t, face_inputs(res), w, h, muted=drv.muted, jaw=jaw_open(res))
        self.out.update(t, o.command, drv.muted)
        ms = (time.perf_counter() - p0) * 1000
        self.times.append(ms)

        self.send_preview(t, img, res)
        self.record_video(img, res, o, ms)
        self.take_photo(t, img, res, drv)
        self.report(t, o, ms, drv)
        if self.a.show:
            self.show_window(fr.rgb, o)

    # --- after the alert is out ---
    def send_preview(self, t: float, img: np.ndarray, res: FaceResult) -> None:
        """Camera picture for the phone, only while one asks for it."""
        if t - self.last_preview < preview.INTERVAL_S or not self.shared.preview_wanted():
            return
        self.last_preview = t
        try:
            self.shared.set_preview(preview.render(img, res.landmarks))
        except Exception as e:  # noqa: BLE001
            say(f"preview failed: {type(e).__name__}: {e}")

    def take_photo(self, t: float, img: np.ndarray, res: FaceResult, drv: Driver) -> None:
        """Pictures for judging an alert, only during a trip and only in memory."""
        if drv.log is None or self.a.no_web:
            return
        try:
            self.shared.photos.add(t, img, res.landmarks)
        except Exception as e:  # noqa: BLE001
            say(f"alert picture failed: {type(e).__name__}: {e}")

    def record_video(self, img: np.ndarray, res: FaceResult, o: FrameOut, ms: float) -> None:
        """Test recordings (--record, --record-raw)."""
        if self.raw is not None:
            self.raw.write(img, None)
        if self.rec is not None:
            try:
                self.rec.write(img, res.landmarks, state=o.state, kind=o.command.kind, led=o.command.led,
                               closed_s=o.closed_s, l1_share=o.l1_share, l1_threshold=o.l1_threshold,
                               fps=self.mon.rules.health.fps, ms=ms)
            except Exception as e:  # noqa: BLE001
                say(f"recording failed, stopped: {e}")
                self.rec = None

    def report(self, t: float, o: FrameOut, ms: float, drv: Driver) -> None:
        """Trip log and learning, web page, status line."""
        try:
            drv.note_frame(o, ms)
        except Exception as e:  # noqa: BLE001
            if t - self.last_print >= 1.0:
                say(f"trip log/profile write failed: {type(e).__name__}: {e}")
        fps, typical_ms = self.mon.rules.health.fps, float(np.median(self.times[-24:]))
        self.shared.publish(o, fps=fps, ms=typical_ms, muted=drv.muted, profile=drv.profile["name"],
                            calib_progress=self.mon.calibration_progress, trip=drv.trip_status(t),
                            learning=drv.learning_status(), settings=drv.rules_settings(),
                            new_driver=drv.is_new)
        if t - self.last_print >= 1.0 or o.onsets:
            say(status_line(o, fps, typical_ms))
            self.last_print = t

    def show_window(self, rgb: np.ndarray, o: FrameOut) -> None:
        """Preview window on a laptop (--show): q quits, r calibrates again."""
        import cv2
        bgr = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
        col = {"green": (0, 170, 0), "blue": (255, 120, 0), "yellow": (0, 200, 255), "red": (0, 0, 255),
               "white": (255, 255, 255)}[o.command.led]
        cv2.rectangle(bgr, (0, 0), (bgr.shape[1], 40), col, -1)
        cv2.putText(bgr, f"{o.state} {o.command.kind}", (10, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 0), 2)
        cv2.imshow("E05_DDD", bgr)
        key = cv2.waitKey(1) & 0xFF
        if key == ord("q"):
            self.quit = True
        if key == ord("r"):
            self.shared.post("recalibrate")

    # --- stop ---
    def close(self) -> None:
        """Buzzer off first, then close the rest, each step even if the one before failed."""
        for sig in (signal.SIGTERM, signal.SIGINT, signal.SIGHUP):  # a second Ctrl+C must not leave the buzzer on
            signal.signal(sig, signal.SIG_IGN)
        for part, step in ((self.out, "close"), (self.drv, "end_trip"), (self.rec, "close"), (self.raw, "close"),
                           (self.cam, "stop"), (self.face, "close")):
            if part is None:
                continue
            try:
                getattr(part, step)()
            except Exception as e:  # noqa: BLE001
                say(f"shutdown: {type(part).__name__}.{step} failed: {e}")
        if self.times:
            say(f"processed {len(self.times)} frames, median {np.median(self.times):.1f} ms, "
                f"p95 {np.percentile(self.times, 95):.1f} ms; transitions {self.mon.sm.history}")


def catch_stop_signals() -> None:
    """Stopping the service or closing the SSH session ends the program like Ctrl+C."""
    def stop(*_):
        raise KeyboardInterrupt
    signal.signal(signal.SIGTERM, stop)
    if signal.getsignal(signal.SIGHUP) != signal.SIG_IGN:  # under nohup it stays ignored
        signal.signal(signal.SIGHUP, stop)


def main() -> None:
    App(parse_args()).run()


if __name__ == "__main__":
    main()
