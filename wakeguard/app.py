"""E05_DDD product app: camera -> face -> Monitor (calibration, GRU, rules, state machine) -> LED / buzzer.

    python -m wakeguard.app                          # laptop webcam (dev), console status once per second
    python -m wakeguard.app --backend rpicam         # Pi camera
    python -m wakeguard.app --seconds 60 --show      # stop after 60 s, preview window with the status
    python -m wakeguard.app --video clip.mp4         # a recording played in real time (dev, demo fallback)
Dashboard: http://<host>:5051/ (wakeguard/web); --no-web to run without it.

Frames are processed at 12 fps (the GRU's training rate); extra camera frames are dropped. A camera that delivers
nothing for CAMERA_STALL_S puts the system in FAULT, which is announced (never a silent "awake").
Outputs: wakeguard/io/hal.Annunciator (one buzzer rhythm per layer, GPIO on the Pi, a recording mock elsewhere).
Self-test at boot: models load, the camera delivers a frame within 3 s, the LED/buzzer driver accepts commands.
Trips: one log file each. A trip starts when a calibration completes and no trip is running; it ends on the
"end_trip" action, on shutdown (Ctrl+C or SIGTERM) or when the driver changes. Outside a trip nothing is logged.
Learning (wakeguard/learning): each trip start picks the sounding L1 arm from the driver's posterior; alert reviews
and L2/L3 closures update it. Outside a trip only a review writes (to that trip's log and its driver's profile).
"""
from __future__ import annotations

import argparse
import json
import signal
import time

import numpy as np

from wakeguard import config as C
from wakeguard.events import trips
from wakeguard.events.log import EventLog
from wakeguard.io.hal import Annunciator, MockDriver
from wakeguard.learning import bandit as rl
from wakeguard.monitor import FrameOut, Monitor
from wakeguard.rules.drowsiness import DEFAULT_ARM
from wakeguard.web.state import Profiles, Shared
from wakeguard.vision.capture import apply_color_mode, open_source
from wakeguard.vision.face_onnx import FaceOnnx
from wakeguard.web import preview
from wakeguard.vision.features import face_inputs, jaw_open


def say(text: str) -> None:
    """Status line for a person or the service log. A full disk behind stdout must never stop the monitor."""
    try:
        print(text, flush=True)
    except OSError:
        pass


def rotate_frame(rgb: np.ndarray, degrees: int) -> np.ndarray:
    """Clockwise rotation by a multiple of 90 degrees (np.rot90 turns counter-clockwise, hence the minus)."""
    return rgb if degrees % 360 == 0 else np.ascontiguousarray(np.rot90(rgb, k=-(degrees // 90)))


def status_line(o: FrameOut, fps: float, ms: float) -> str:
    c = o.command
    ema = "  -  " if o.ema is None else f"{o.ema:+.2f}"
    return (f"[{o.t:7.1f}s] {o.state:11s} {c.kind:11s} face {'Y' if o.face else 'n'}  ema {ema}  "
            f"L1 {o.l1_share:4.0%}/{o.l1_threshold:.0%}  closed {o.closed_s:4.1f}s  away {'Y' if o.distracted else 'n'}  {fps:4.1f} fps {ms:5.1f} ms"
            + (f"  | {c.message}" if c.message else "") + (f"  events {o.onsets}" if o.onsets else ""))


class Driver:
    """Applies the dashboard's queued actions and owns the trip log, both on the camera loop's thread
    (see wakeguard/web/state.py)."""

    def __init__(self, mon: Monitor, profiles: Profiles, name: str, muted: bool, source: str,
                 rng: np.random.Generator | None = None):
        self.mon, self.profiles, self.source = mon, profiles, source
        self.rng = rng or np.random.default_rng()
        self._now = 0.0
        self._onsets: list[tuple[float, str]] = []  # L1 onsets of every arm in the running trip
        self._pending: dict[int, tuple[float, str]] = {}  # reviews waiting for their window: alert_id -> (t, value)
        self._closure_counted = False  # one implicit reward per L2/L3 alert
        self.log: EventLog | None = None  # open only while a trip runs
        self._trip_t0 = 0.0
        self.muted = muted
        self._unsaved = False  # True: this profile lives in memory only
        try:
            self.profile = profiles.load(name)
        except (OSError, ValueError) as e:  # storage trouble or a name clash must not keep the monitor from starting
            say(f"profile {name!r} not loaded ({e}): a temporary one is used, nothing learned in it is kept")
            self.profile, self._unsaved = profiles._new(name), True  # never written: the file may be someone else's
        self._save_profile()
        self._load_bandit()
        self._load_rules()
        self.last_alert: dict | None = None  # most recent alert command, for feedback context (RL input)

    def _save_profile(self) -> None:
        """The current driver's profile. A disk that refuses the write costs the learning, never the monitoring."""
        if self._unsaved:
            return
        try:
            self.profiles.save(self.profile)
        except OSError as e:
            say(f"profile not saved: {e}")

    # --- driver settings: distraction time and yawn count, each only from its fixed list of choices ----------------
    def _load_rules(self) -> None:
        """The profile's settings; a missing or out-of-range value falls back to the default."""
        saved = self.profile.get("rules")
        if not isinstance(saved, dict):
            saved = {}
        r = self.mon.rules
        on = saved.get("distraction_alert")
        r.distraction_alerts = on if isinstance(on, bool) else C.DISTRACTION_ALERTS
        try:
            r.distraction.need_s = saved.get("distraction_s", C.DISTRACT_S)
        except (ValueError, TypeError):
            r.distraction.need_s = C.DISTRACT_S
        try:
            r.yawn.need = saved.get("yawn_count", C.YAWN_COUNT)
        except (ValueError, TypeError):
            r.yawn.need = C.YAWN_COUNT

    def rules_settings(self) -> dict:
        r = self.mon.rules
        return {"distraction_alert": r.distraction_alerts, "distraction_s": r.distraction.need_s, "yawn_count": r.yawn.need,
                "distraction_choices": list(C.DISTRACT_S_CHOICES), "yawn_choices": list(C.YAWN_COUNT_CHOICES)}

    def _set_rules(self, act: dict) -> None:
        r = self.mon.rules
        if "distraction_alert" in act:
            r.distraction_alerts = act["distraction_alert"]
        if "distraction_s" in act:
            r.distraction.need_s = act["distraction_s"]
        if "yawn_count" in act:
            r.yawn.need = act["yawn_count"]
        self.profile["rules"] = {"distraction_alert": r.distraction_alerts, "distraction_s": r.distraction.need_s,
                                 "yawn_count": r.yawn.need}
        self._save_profile()

    # --- learning (RL): chooses among DEFAULT_ARMS only; L2/L3, mute and arbiter rules are out of its reach -----
    def _load_bandit(self) -> None:
        self.bandit = rl.Bandit.from_dict(self.profile.get("bandit"), self.rng)
        self._refresh_probs()

    def _refresh_probs(self) -> None:
        self.probs = (self.bandit.probs() if C.RL_ENABLED
                      else {a: float(a == DEFAULT_ARM) for a in self.bandit.arms})

    def learning_status(self) -> dict:
        return {"arm": self.mon.rules.drowsy.active, "probs": self.probs, "updates": self.bandit.updates}

    def _update(self, driver: str, rewards: dict, revert: dict | None = None) -> dict:
        """Moves one driver's posterior and saves it; returns what the rl_update record says."""
        current = driver == self.profile["name"]
        prof = self.profile if current else self.profiles.load(driver)
        b = self.bandit if current else rl.Bandit.from_dict(prof.get("bandit"), self.rng)
        if revert:
            b.revert(revert)
        b.update(rewards)
        prof["bandit"] = b.to_dict()
        if current:
            self._save_profile()
            self._refresh_probs()
        else:
            self.profiles.save(prof)
        return {"arms": rewards, **({"reverted": revert} if revert else {}), "posterior": prof["bandit"]["arms"]}

    def _review_update(self, path, driver: str, alert_id: int, value: str, onsets, t_alert: float) -> dict | None:
        """None when this answer was already counted; a changed answer replaces the earlier one."""
        done = [r for r in trips._records(path) if r.get("type") == "rl_update" and r.get("alert_id") == alert_id]
        if done and done[-1].get("value") == value:
            return None
        info = self._update(driver, rl.review_rewards(onsets, t_alert, value), done[-1]["arms"] if done else None)
        return {"reason": f"review_{value}", "alert_id": alert_id, "value": value, **info}

    def _review(self, t: float, trip_id: str, alert_id: int, value: str) -> None:
        """A saved review of an L1 alert. During its trip it waits until RL_WINDOW_S after the alert (arms may
        still fire); after the trip it counts at once, without an EMA check."""
        path = trips.trip_path(C.LOG_DIR, trip_id)
        if path is None:
            return
        records = trips._records(path)
        onsets, alerts = rl.parse_log(records)
        t_alert, level = alerts[alert_id]
        driver = records[0].get("driver")
        if level != "L1" or not driver:
            return
        if self.log is not None and path == self.log.path:
            self._pending[alert_id] = (t_alert, value)
            self._mature(t)
            return
        info = self._review_update(path, driver, alert_id, value, onsets, t_alert)
        if info is not None:  # no "t": the record belongs to a finished trip, not to this run's clock
            with open(path, "a", encoding="utf-8") as f:
                f.write(json.dumps({"type": "rl_update", "wall": time.strftime("%Y-%m-%dT%H:%M:%S"), **info},
                                   ensure_ascii=False) + "\n")

    def _mature(self, t: float, everything: bool = False) -> None:
        if self.log is None:
            return
        for alert_id, (t_alert, value) in list(self._pending.items()):
            if everything or t >= t_alert + C.RL_WINDOW_S:
                del self._pending[alert_id]
                info = self._review_update(self.log.path, self.profile["name"], alert_id, value, self._onsets, t_alert)
                if info is not None:
                    self.log.record(t, "rl_update", **info)

    def _learn_frame(self, o: FrameOut) -> None:
        if self.log is None:
            return
        self._onsets += [(o.t, e) for e in o.onsets if e.startswith("L1:")]
        if self.mon.rules.micro.level == 0:
            self._closure_counted = False
        if ("L2" in o.onsets or "L3" in o.onsets) and not self._closure_counted and self.mon.sm.runs_l1:
            self._closure_counted = True  # L1 arms were running, so "silent" means something
            info = self._update(self.profile["name"], rl.closure_rewards(self._onsets, o.t))
            self.log.record(o.t, "rl_update", reason="closure", **info)
        self._mature(o.t)

    def _flush_reviews(self) -> None:
        if self.log is None:
            return
        try:
            self._mature(self._now, everything=True)
        except (OSError, ValueError, KeyError, TypeError) as e:  # learning must never stop the monitor
            say(f"learning update failed: {e}")
        self._pending.clear()

    # --- trips ------------------------------------------------------------------------------------------------
    def start_trip(self, t: float) -> None:
        self._refresh_probs()
        arm = self.bandit.sample() if C.RL_ENABLED else DEFAULT_ARM
        self.mon.rules.drowsy.active = arm  # before the log opens: trip_start.active_arm names it
        self._onsets, self._pending, self._closure_counted = [], {}, False
        self.log = EventLog(source=self.source, active_arm=self.mon.rules.drowsy.active, driver=self.profile["name"])
        self._trip_t0 = t
        if C.RL_ENABLED:
            self.log.record(t, "rl_choice", arm=arm, probs=self.probs)
            say(f"learning: arm {arm}, selection probabilities {self.probs}")
        if self.muted:
            self.log.user(t, "mute", profile=self.profile["name"])
        self.profile["trips"] = int(self.profile.get("trips", 0)) + 1
        say(f"trip started: {self.log.path}")

    def end_trip(self) -> None:
        if self.log is None:
            return
        self._flush_reviews()
        summary = self.log.close()
        say(f"trip ended: {self.log.path}  summary: {summary}")
        self.log = None

    def trip_status(self, t: float) -> dict | None:
        if self.log is None:
            return None
        return {"trip_id": self.log.path.stem, "elapsed_s": round(t - self._trip_t0, 1), "counts": dict(self.log.alerts)}

    def record(self, t: float, type_: str, **info) -> None:
        if self.log is not None:
            self.log.record(t, type_, **info)

    # --- per frame and per action -------------------------------------------------------------------------------
    def note_frame(self, o: FrameOut, ms: float) -> None:
        self._now = o.t
        if o.command.kind in ("drowsy", "microsleep", "sleep", "distracted", "yawn") and (
                self.last_alert is None or self.last_alert["kind"] != o.command.kind or o.onsets):
            self.last_alert = {"kind": o.command.kind, "t": round(o.t, 2), "events": list(o.onsets)}
        if "calibrated" in o.onsets and self.mon.base is not None:
            if self.log is None:  # a recalibration during a trip stays in that trip
                self.start_trip(o.t)
            self.profile["last_baseline"] = [round(float(v), 5) for v in self.mon.base]
            self.profile["last_calibrated"] = time.strftime("%Y-%m-%dT%H:%M:%S")
            self._save_profile()
        if self.log is not None:
            self.log.frame(o, ms)
            if C.RL_ENABLED:
                try:
                    self._learn_frame(o)
                except (OSError, ValueError, KeyError, TypeError) as e:  # learning must never stop the monitor
                    say(f"learning update failed: {e}")

    def apply(self, t: float, act: dict) -> None:
        a = act["action"]
        if a == "review":  # may concern a finished trip; the review record is the log of this action
            try:
                trips.append_review(C.LOG_DIR, act["trip_id"], act["alert_id"], act["value"])
            except (OSError, ValueError) as e:  # a failed review must never stop the monitor
                say(f"review not saved: {e}")
                return
            if C.RL_ENABLED:
                try:
                    self._review(t, act["trip_id"], act["alert_id"], act["value"])
                except (OSError, ValueError, KeyError, TypeError, IndexError) as e:
                    say(f"learning update failed: {e}")
            return
        driver_before = self.profile["name"]
        if a == "mute":
            self.muted = True
        elif a == "unmute":
            self.muted = False
        elif a == "acknowledge":
            self.mon.rules.arbiter.acknowledge_l1()
        elif a == "recalibrate":
            self.mon.recalibrate(t)
        elif a == "set_rules":
            self._set_rules(act)
        elif a == "select_profile":
            new = self.profiles.load(act["name"])  # may refuse (name clash): then nothing below has happened
            changed = act["name"] != driver_before
            if changed:
                self._flush_reviews()  # they belong to the driver of this trip
                self.last_alert = None
            self.profile, self._unsaved = new, False
            self._save_profile()
            self._load_bandit()
            self._load_rules()
            self.mon.recalibrate(t, new_driver=changed)  # a new driver needs their own baseline and offset
        info = {k: v for k, v in act.items() if k != "action"}
        if a == "feedback":
            o = self.mon.rules
            info.update(last_alert=self.last_alert, arm=o.drowsy.active, ema=None if self.mon.alarm.s is None
                        else round(float(self.mon.alarm.s), 3), l1_share=round(o.drowsy.share, 3))
        if self.log is not None:
            self.log.user(t, a, profile=self.profile["name"], **info)
        if a == "end_trip" or self.profile["name"] != driver_before:
            self.end_trip()


def main() -> None:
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

    def stop(*_):  # systemd stops the service with SIGTERM: end the trip as on Ctrl+C
        raise KeyboardInterrupt
    signal.signal(signal.SIGTERM, stop)  # before the outputs start: from then on, every exit goes through finally
    if signal.getsignal(signal.SIGHUP) != signal.SIG_IGN:  # a closed SSH session; under nohup it stays ignored
        signal.signal(signal.SIGHUP, stop)
    out = Annunciator()
    out.start(clock=now)
    drv: Driver | None = None
    rec = None
    raw = None
    times: list[float] = []  # read by finally, so it must exist before try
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
        while first is None and now() < 3.0:  # self-test: models loaded above; the camera must deliver a frame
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
                except Exception as e:  # noqa: BLE001  a bad driver action must never stop the monitor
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
            next_t = max(next_t + 1.0 / C.FPS, t - 0.5)  # fell behind: resync instead of bursting
            p0 = time.perf_counter()
            img = apply_color_mode(rotate_frame(fr.rgb, a.rotate), a.color)
            h, w = img.shape[:2]
            res = face.detect(img)
            o = mon.step(t, face_inputs(res), w, h, muted=drv.muted, jaw=jaw_open(res))
            out.update(t, o.command, drv.muted)
            ms = (time.perf_counter() - p0) * 1000
            if t - last_preview >= preview.INTERVAL_S and shared.preview_wanted():  # only while a phone looks
                last_preview = t
                try:
                    shared.set_preview(preview.render(img, res.landmarks))
                except Exception as e:  # noqa: BLE001  the optional preview must never stop the monitor
                    say(f"preview failed: {type(e).__name__}: {e}")
            times.append(ms)
            if raw is not None:
                raw.write(img, None)  # never raises: a full queue drops the frame
            if rec is not None:
                try:
                    rec.write(img, res.landmarks, state=o.state, kind=o.command.kind, led=o.command.led,
                              closed_s=o.closed_s, l1_share=o.l1_share, l1_threshold=o.l1_threshold,
                              fps=mon.rules.health.fps, ms=ms)
                except Exception as e:  # noqa: BLE001  the optional recording must never stop the monitor
                    say(f"recording failed, stopped: {e}")
                    rec = None
            try:
                drv.note_frame(o, ms)
            except Exception as e:  # noqa: BLE001  e.g. disk full: logging must never stop the monitor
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
        # Silence first: stopping the camera can take seconds, and the buzzer must not keep its last rhythm meanwhile.
        # A second Ctrl+C / SIGTERM must not cut this short (it left GPIO23 high: buzzer stuck on), and each step runs
        # even if the one before fails.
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
