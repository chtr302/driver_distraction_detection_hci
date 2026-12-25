"""Main program: camera -> face -> Monitor -> LED, buzzer and web page."""
from __future__ import annotations

import argparse
import signal
import time

import numpy as np

from wakeguard import config as C
from wakeguard.console import say
from wakeguard.driver import Driver
from wakeguard.io.hal import Annunciator, MockDriver
from wakeguard.monitor import FrameOut, Monitor
from wakeguard.web.state import Profiles, Shared
from wakeguard.vision.capture import apply_color_mode, open_source
from wakeguard.vision.face_onnx import FaceOnnx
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


def main() -> None:
    """Starts everything, then handles one camera frame per loop."""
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
    face = FaceOnnx(threads=C.FACE_THREADS)
    mon = Monitor()
    t0 = time.monotonic()
    now = lambda: time.monotonic() - t0  # noqa: E731

    def stop(*_):
        raise KeyboardInterrupt
    signal.signal(signal.SIGTERM, stop)
    if signal.getsignal(signal.SIGHUP) != signal.SIG_IGN:  # SSH session closed
        signal.signal(signal.SIGHUP, stop)
    out = Annunciator()
    out.start(clock=now)
    drv: Driver | None = None
    rec = None
    raw = None
    times: list[float] = []
    try:
        shared, profiles = Shared(), Profiles()
        if a.record:
            from wakeguard.recorder import Recorder
            rec = Recorder(a.record, fps=C.FPS)
            say(f"recording to {rec.path} (test/demo only)")
        if a.record_raw:
            from wakeguard.recorder import Recorder
            raw = Recorder(a.record_raw, fps=C.FPS, overlay=False, quality=90, backlog=6)
            say(f"recording raw frames to {raw.path} (test/dev only)")
        drv = Driver(mon, profiles, a.profile, a.mute, source=a.video or a.backend)

        if not a.no_web:
            from wakeguard.web.server import serve
            serve(shared, profiles, a.host, a.port)
            say(f"dashboard: http://{'localhost' if a.host == '0.0.0.0' else a.host}:{a.port}/")

        cam.start()
        first = None
        while first is None and now() < 3.0:  # self-test: a frame within 3 s
            first = cam.read()
        io_ok = out.self_test(clock=now)
        reason = "" if first is not None and io_ok else ("no camera frame in 3 s" if first is None else "LED/buzzer driver")
        shared.set_outputs(io_ok, simulated=isinstance(out.driver, MockDriver))
        mon.start(now(), self_test_ok=first is not None and io_ok, reason=reason)
        say(f"self-test {'passed' if not reason else 'FAILED: ' + reason} (outputs: {type(out.driver).__name__}); "
              f"calibrating: look ahead, stay awake for {C.CALIB_S:.0f} s")

        next_t, last_frame_t, last_print = now(), now(), -1.0
        last_preview = -1.0
        stalled = False
        cv2 = None
        if a.show:
            import cv2
        while a.seconds <= 0 or now() < a.seconds:
            fr = cam.read()
            t = now()
            for act in shared.take_actions():
                try:
                    drv.apply(t, act)
                except Exception as e:  # noqa: BLE001
                    say(f"action {act.get('action')} failed: {type(e).__name__}: {e}")
            if fr is None:
                if t - last_frame_t > C.CAMERA_STALL_S:
                    cmd = mon.stalled(t, t - last_frame_t)
                    out.update(t, cmd, drv.muted)
                    shared.publish_fault(t, cmd, drv.muted, drv.profile["name"], trip=drv.trip_status(t))
                    if not stalled:
                        drv.record(t, "fault", reason="camera stalled", message=cmd.message)
                        stalled = True
                    if t - last_print >= 1.0:
                        say(f"[{t:7.1f}s] FAULT: {cmd.message}")
                        last_print = t
                    time.sleep(0.05)
                continue
            last_frame_t = t
            if stalled:
                drv.record(t, "fault_end", reason="camera back")
                stalled = False
            mon.sm.camera_back(t)
            if t < next_t:
                continue
            next_t = max(next_t + 1.0 / C.FPS, t - 0.5)  # after a delay, do not rush to catch up
            p0 = time.perf_counter()
            img = apply_color_mode(rotate_frame(fr.rgb, a.rotate), a.color)
            h, w = img.shape[:2]
            res = face.detect(img)
            o = mon.step(t, face_inputs(res), w, h, muted=drv.muted, jaw=jaw_open(res))
            out.update(t, o.command, drv.muted)
            ms = (time.perf_counter() - p0) * 1000
            if t - last_preview >= preview.INTERVAL_S and shared.preview_wanted():
                last_preview = t
                try:
                    shared.set_preview(preview.render(img, res.landmarks))
                except Exception as e:  # noqa: BLE001
                    say(f"preview failed: {type(e).__name__}: {e}")
            times.append(ms)
            if raw is not None:
                raw.write(img, None)
            if rec is not None:
                try:
                    rec.write(img, res.landmarks, state=o.state, kind=o.command.kind, led=o.command.led,
                              closed_s=o.closed_s, l1_share=o.l1_share, l1_threshold=o.l1_threshold,
                              fps=mon.rules.health.fps, ms=ms)
                except Exception as e:  # noqa: BLE001
                    say(f"recording failed, stopped: {e}")
                    rec = None
            try:
                drv.note_frame(o, ms)
            except Exception as e:  # noqa: BLE001
                if t - last_print >= 1.0:
                    say(f"trip log/profile write failed: {type(e).__name__}: {e}")
            shared.publish(o, fps=mon.rules.health.fps, ms=float(np.median(times[-24:])), muted=drv.muted,
                           profile=drv.profile["name"], calib_progress=mon.calibration_progress,
                           trip=drv.trip_status(t), learning=drv.learning_status(), settings=drv.rules_settings())
            if t - last_print >= 1.0 or o.onsets:
                say(status_line(o, mon.rules.health.fps, float(np.median(times[-24:]))))
                last_print = t
            if cv2 is not None:
                bgr = cv2.cvtColor(fr.rgb, cv2.COLOR_RGB2BGR)
                col = {"green": (0, 170, 0), "blue": (255, 120, 0), "yellow": (0, 200, 255), "red": (0, 0, 255),
                       "white": (255, 255, 255)}[o.command.led]
                cv2.rectangle(bgr, (0, 0), (w, 40), col, -1)
                cv2.putText(bgr, f"{o.state} {o.command.kind}", (10, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 0), 2)
                cv2.imshow("E05_DDD", bgr)
                key = cv2.waitKey(1) & 0xFF
                if key == ord("q"):
                    break
                if key == ord("r"):
                    shared.post("recalibrate")
    except KeyboardInterrupt:
        pass
    finally:
        # Buzzer off first. A second Ctrl+C must not interrupt this, or the buzzer could stay on.
        signal.signal(signal.SIGTERM, signal.SIG_IGN)
        signal.signal(signal.SIGINT, signal.SIG_IGN)
        signal.signal(signal.SIGHUP, signal.SIG_IGN)
        for step in (out.close, drv.end_trip if drv else None, rec.close if rec else None, raw.close if raw else None, cam.stop, face.close):
            if step is None:
                continue
            try:
                step()
            except Exception as e:  # noqa: BLE001
                say(f"shutdown: {getattr(step, '__qualname__', step)} failed: {e}")
        if times:
            say(f"processed {len(times)} frames, median {np.median(times):.1f} ms, p95 {np.percentile(times, 95):.1f} ms;"
                  f" transitions {mon.sm.history}")


if __name__ == "__main__":
    main()
