"""WakeGuard product app: camera -> face -> Monitor (calibration, GRU, rules, state machine) -> LED / buzzer.

    python -m wakeguard.app                          # laptop webcam (dev), console status once per second
    python -m wakeguard.app --backend rpicam         # Pi camera
    python -m wakeguard.app --seconds 60 --show      # stop after 60 s, preview window with the status

Frames are processed at 12 fps (the GRU's training rate); extra camera frames are dropped. A camera that delivers
nothing for CAMERA_STALL_S puts the system in FAULT, which is announced (never a silent "awake").
Week 1 scope: the output adapter maps commands onto today's 3-level HAL (wakeguard/io/feedback.py); distinct
patterns per layer, the web dashboard, event log and watchdog come in week 2 (docs/ARCHITECTURE.md).
"""
from __future__ import annotations

import argparse
import time

import numpy as np

from wakeguard import config as C
from wakeguard.monitor import FrameOut, Monitor
from wakeguard.rules.arbiter import Command
from wakeguard.vision.capture import apply_color_mode, open_source
from wakeguard.vision.face_onnx import FaceOnnx
from wakeguard.vision.features import face_inputs

HAL_LEVEL = {"ok": 0, "calibrating": 0, "drowsy": 1, "distracted": 1, "no_face": 1, "degraded": 1, "fault": 1,
             "microsleep": 2, "sleep": 2}


class Outputs:
    """Adapter from Command to the current FeedbackHAL (levels 0/1/2). Replaced by wakeguard/io/hal.py in week 2."""

    def __init__(self, hal=None):
        if hal is None:
            from wakeguard.io.feedback import FeedbackHAL
            hal = FeedbackHAL()
        self.hal = hal
        self.last_kind = None

    def apply(self, cmd: Command, muted: bool) -> None:
        if cmd.kind == "calibrating":
            self.hal.set_calibration_mode(True)
        else:
            self.hal.trigger(HAL_LEVEL[cmd.kind], muted=muted and cmd.mutable)
        self.last_kind = cmd.kind

    def close(self) -> None:
        self.hal.cleanup()


def status_line(o: FrameOut, fps: float, ms: float) -> str:
    c = o.command
    ema = "  -  " if o.ema is None else f"{o.ema:+.2f}"
    return (f"[{o.t:7.1f}s] {o.state:11s} {c.kind:11s} face {'Y' if o.face else 'n'}  ema {ema}  "
            f"L1 {o.l1_share:4.0%}/{o.l1_threshold:.0%}  closed {o.closed_s:4.1f}s  away {'Y' if o.distracted else 'n'}  {fps:4.1f} fps {ms:5.1f} ms"
            + (f"  | {c.message}" if c.message else "") + (f"  events {o.onsets}" if o.onsets else ""))


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--backend", default="cv2", choices=["cv2", "rpicam", "picamera2"])
    ap.add_argument("--camera", type=int, default=C.CAMERA_INDEX)
    ap.add_argument("--color", default="gray3", help="gray3 (as the training data) or rgb")
    ap.add_argument("--seconds", type=float, default=0, help="stop after this many seconds (0 = until Ctrl+C)")
    ap.add_argument("--show", action="store_true", help="preview window (dev only)")
    ap.add_argument("--mute", action="store_true", help="start muted (L2/L3 and distraction still sound)")
    a = ap.parse_args()

    cam = open_source(a.backend, index=a.camera, width=C.FRAME_WIDTH, height=C.FRAME_HEIGHT)
    face = FaceOnnx()
    mon = Monitor()
    out = Outputs()
    t0 = time.monotonic()
    now = lambda: time.monotonic() - t0  # noqa: E731

    cam.start()
    first = None
    while first is None and now() < 3.0:  # self-test: models loaded above; the camera must deliver a frame
        first = cam.read()
    mon.start(now(), self_test_ok=first is not None, reason="" if first else "no camera frame in 3 s")
    print(f"self-test {'passed' if first else 'FAILED'}; calibrating: look ahead, stay awake for {C.CALIB_S:.0f} s",
          flush=True)

    next_t, last_frame_t, last_print = now(), now(), -1.0
    times: list[float] = []
    cv2 = None
    if a.show:
        import cv2
    try:
        while a.seconds <= 0 or now() < a.seconds:
            fr = cam.read()
            t = now()
            if fr is None:
                if t - last_frame_t > C.CAMERA_STALL_S:
                    mon.sm.camera_stall(t)
                    cmd = mon.rules.arbiter.step(t, mon.sm.state)
                    out.apply(cmd, a.mute)
                    if t - last_print >= 1.0:
                        print(f"[{t:7.1f}s] FAULT: {cmd.message}", flush=True)
                        last_print = t
                continue
            last_frame_t = t
            mon.sm.camera_back(t)
            if t < next_t:
                continue
            next_t = max(next_t + 1.0 / C.FPS, t - 0.5)  # fell behind: resync instead of bursting
            p0 = time.perf_counter()
            img = apply_color_mode(fr.rgb, a.color)
            h, w = img.shape[:2]
            o = mon.step(t, face_inputs(face.detect(img)), w, h, muted=a.mute)
            out.apply(o.command, a.mute)
            ms = (time.perf_counter() - p0) * 1000
            times.append(ms)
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
                    mon.recalibrate(t)
    except KeyboardInterrupt:
        pass
    finally:
        cam.stop()
        face.close()
        out.close()
        if times:
            print(f"processed {len(times)} frames, median {np.median(times):.1f} ms, p95 {np.percentile(times, 95):.1f} ms;"
                  f" transitions {mon.sm.history}", flush=True)


if __name__ == "__main__":
    main()
