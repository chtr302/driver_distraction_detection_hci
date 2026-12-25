"""Fixes from the code review of 2026-12-25 (batch A): each fix, plus guards so that it does not go too far."""
import os
import signal
import subprocess
import sys
import time

import numpy as np
import pytest

from wakeguard import config as C
from wakeguard.console import say
from wakeguard.driver import Driver
from wakeguard.io.hal import Annunciator, MockDriver
from wakeguard.monitor import Monitor
from wakeguard.rules.arbiter import Command
from wakeguard.state_machine import State
from wakeguard.vision import capture
from wakeguard.web.state import Profiles, Shared

DT = 1.0 / C.FPS


class FakeGru:
    """Stands in for the GRU: `s` is the smoothed score the L1 arms see."""
    s, last_z = 0.0, 0.0

    def reset(self, *a, **k):
        pass

    def step(self, x, found):
        pass


def face(closed=False, blink=0.1, ear=0.3):
    blend = np.zeros(8)
    blend[:2] = 0.8 if closed else blink
    v = (0.08 if closed else ear) * 40 / 2  # six points of an eye 40 px wide with the wanted aspect ratio
    eye = [(300 + x, 200 + y) for x, y in ((0, 0), (10, -v), (30, -v), (40, 0), (30, v), (10, v))]
    return blend, np.array(eye * 2) / [640, 480], np.eye(4).reshape(16)


def drive(mon, t, until, look):
    """look(t) -> face inputs. Returns the time after the last frame and [(t, onset)]."""
    if mon.sm.state == State.BOOT:
        mon.start(t)
    seen = []
    while t < until:
        o = mon.step(t, look(t), 640, 480)
        seen += [(t, e) for e in o.onsets]
        t += DT
    return t, seen


def names(seen):
    return [e for _, e in seen]


# --- calibration ------------------------------------------------------------------------------------------------
def test_eyes_closed_during_calibration_do_not_become_the_baseline():
    mon = Monitor(alarm=FakeGru())
    _, seen = drive(mon, 0.0, 70, lambda t: face(closed=t > 12))
    assert "calib_retry" in names(seen)
    assert mon.rules.micro.level == 3  # was: calibrated at 30 s, silent from 32 s on


def test_after_the_retry_calibration_completes_and_l3_works():
    mon = Monitor(alarm=FakeGru())
    _, seen = drive(mon, 0.0, 90, lambda t: face(closed=12 < t < 30.5 or t > 80))
    assert [e for e in names(seen) if e.startswith("calib")] == ["calib_retry", "calibrated"]
    assert any(e == "L3" and t > 80 for t, e in seen)


def test_awake_driver_with_narrow_eyes_still_calibrates():
    # measured on our own recordings: an awake person whose open eyes read as closed against the population
    mon = Monitor(alarm=FakeGru())
    _, seen = drive(mon, 0.0, 91, lambda t: face(blink=0.6, ear=0.12))
    assert [e for e in names(seen) if e.startswith("cal")] == ["calib_look_ahead"] * 2 + ["calibrated"]
    assert "closure_weak" in names(seen) and mon.closure_weak  # accepted at last, with a warning


def test_looking_down_is_asked_to_look_ahead_then_works():
    mon = Monitor(alarm=FakeGru())
    t, seen = drive(mon, 0.0, 31, lambda t: face(blink=0.6, ear=0.25))
    assert "calib_look_ahead" in names(seen) and mon.sm.state == State.CALIBRATING
    o = mon.step(t, face(), 640, 480)
    assert "đừng nhìn màn hình" in o.command.message and not o.closure_weak
    t, seen = drive(mon, t + DT, 62, lambda t: face())
    assert "calibrated" in names(seen) and not mon.closure_weak
    assert mon.step(t, face(), 640, 480).calib_hint == ""


def test_recalibrating_clears_the_weak_warning():
    mon = Monitor(alarm=FakeGru())
    t, _ = drive(mon, 0.0, 91, lambda t: face(blink=0.6, ear=0.12))
    mon.recalibrate(t)
    assert not mon.step(t, face(), 640, 480).closure_weak


def test_l3_beats_the_look_ahead_message():
    mon = Monitor(alarm=FakeGru())
    drive(mon, 0.0, 31, lambda t: face(blink=0.6, ear=0.25))
    t, _ = drive(mon, 31.0, 35, lambda t: face(closed=True))
    o = mon.step(t, face(closed=True), 640, 480)
    assert o.command.kind == "sleep" and "DỪNG XE" in o.command.message


def test_blinks_and_one_short_closure_do_not_block_calibration():
    mon = Monitor(alarm=FakeGru())
    _, seen = drive(mon, 0.0, 31, lambda t: face(closed=t % 3 < 0.3 or 10 < t < 13))
    assert "calibrated" in names(seen)


def test_camera_stall_restarts_calibration():
    mon = Monitor(alarm=FakeGru())
    drive(mon, 0.0, 1, lambda t: face())
    _, seen = drive(mon, 40.0, 69, lambda t: face())
    assert "calibrated" not in names(seen)  # was: on the first frame after the stall, from 13 frames
    _, seen = drive(mon, 69.0, 71, lambda t: face())
    assert "calibrated" in names(seen)


# --- camera stall -----------------------------------------------------------------------------------------------
def test_l3_keeps_sounding_when_the_camera_stalls_then_becomes_a_fault():
    mon = Monitor(alarm=FakeGru())
    t, _ = drive(mon, 0.0, 45, lambda t: face(closed=t > 40))
    cmd = mon.stalled(t + 2.1, 2.1)
    assert (cmd.kind, cmd.pattern, cmd.mutable) == ("sleep", "sleep", False) and mon.sm.state == State.FAULT
    assert mon.stalled(t + 29.9, 29.9).kind == "sleep"
    cmd = mon.stalled(t + 30.1, 30.1)
    assert (cmd.kind, cmd.chime) == ("fault", "fault")


def test_stall_without_l3_is_a_fault_at_once():
    mon = Monitor(alarm=FakeGru())
    t, _ = drive(mon, 0.0, 40, lambda t: face())
    assert mon.stalled(t + 2.1, 2.1).kind == "fault"


def test_dashboard_shows_the_held_l3_and_a_failed_camera():
    sh = Shared()
    sh.publish_fault(1.0, Command("sleep", "red", "sleep", message="NGỦ GẬT", mutable=False), False, "An")
    s = sh.snapshot()
    assert (s["state"], s["kind"], s["led"], s["pattern"], s["mutable"]) == ("FAULT", "sleep", "red", "sleep", False)
    cam = next(r for r in sh.device() if r["id"] == "camera")
    assert cam["status"] == "fail" and "NGỦ" not in cam["detail"]


# --- driver change ----------------------------------------------------------------------------------------------
def test_new_driver_does_not_inherit_the_l1_of_the_last_one():
    mon = Monitor(alarm=FakeGru())
    t, _ = drive(mon, 0.0, 31, lambda t: face())
    mon.alarm.s = 5.0
    t, seen = drive(mon, t, 160, lambda t: face())
    assert any(e.startswith("L1:") for e in names(seen))
    mon.alarm.s = 0.0
    arm = mon.rules.drowsy.active
    mon.recalibrate(t, new_driver=True)
    assert mon.step(t, face(), 640, 480).command.kind == "calibrating"  # was "drowsy"
    assert mon.rules.drowsy.active == arm
    t, seen = drive(mon, t + DT, t + 60, lambda t: face())
    assert not any(e.startswith("L1:") for e in names(seen))
    mon.alarm.s = 5.0  # the new driver's own drowsiness is not blocked by the old refractory
    _, seen = drive(mon, t, t + 130, lambda t: face())
    assert any(e.startswith("L1:") for e in names(seen))


def test_new_driver_keeps_a_sounding_l3():
    mon = Monitor(alarm=FakeGru())
    t, _ = drive(mon, 0.0, 45, lambda t: face(closed=t > 40))
    mon.recalibrate(t, new_driver=True)
    assert mon.step(t, face(closed=True), 640, 480).command.kind == "sleep"


# --- a hung camera loop -------------------------------------------------------------------------------------------
def test_outputs_announce_a_loop_that_stopped():
    a = Annunciator(MockDriver())
    a.watch(100.0)  # no command yet (models still loading): nothing to say
    a.update(100.0, Command("ok", "green"))
    a.watch(100.0 + C.LOOP_STALL_S - 0.1)
    assert a.driver.led == "green"
    t = 100.0 + C.LOOP_STALL_S + 0.1
    a.watch(t)
    assert a.driver.led == "white" and a.tick(t + 0.01)  # the fault chime
    a.watch(t + 60)
    assert not a.tick(t + 60)  # announced once
    a.update(t + 61, Command("ok", "green"))
    assert a.driver.led == "green"


def test_a_hung_loop_does_not_cut_an_l3_short():
    a = Annunciator(MockDriver())
    a.update(0.0, Command("sleep", "red", "sleep", mutable=False))
    a.watch(C.L3_STALL_HOLD_S - 1)
    assert a.driver.led == "red" and a.tick(C.L3_STALL_HOLD_S - 1)
    a.watch(C.L3_STALL_HOLD_S + 1)
    assert a.driver.led == "white"


def test_live_ticker_runs_the_watch(monkeypatch):
    monkeypatch.setattr(C, "LOOP_STALL_S", 0.05)
    a = Annunciator(MockDriver())
    a.start()
    try:
        a.update(time.monotonic(), Command("ok", "green"))
        deadline = time.monotonic() + 2
        while a.driver.led != "white" and time.monotonic() < deadline:
            time.sleep(0.01)
        assert a.driver.led == "white"
    finally:
        a.close()


# --- rpicam process ---------------------------------------------------------------------------------------------
def camera(tmp_path, code):
    """RpicamSource whose process is a small Python program instead of rpicam-vid."""
    cam = capture.RpicamSource(width=4, height=4)
    cam._cmd = [sys.executable, "-c", code]
    return cam


ONE_FRAME = "import sys,time;sys.stdout.buffer.write(bytes(24));sys.stdout.flush();"


def read_until(cam, done, limit=5.0):
    """Reads until done(frame); returns (seconds, longest single read)."""
    t0, worst = time.monotonic(), 0.0
    while time.monotonic() - t0 < limit:
        a = time.monotonic()
        fr = cam.read()
        worst = max(worst, time.monotonic() - a)
        if done(fr):
            return time.monotonic() - t0, worst
    raise AssertionError("not reached")


def test_dead_camera_process_never_blocks_the_loop_and_is_restarted(tmp_path, monkeypatch):
    monkeypatch.setattr(capture, "RESTART_BACKOFF_S", 1.5)
    cam = camera(tmp_path, ONE_FRAME + "time.sleep(0.5)")
    cam.start()
    try:
        read_until(cam, lambda f: f is not None)
        _, worst = read_until(cam, lambda f: f is not None)  # the frame of the next process
        assert cam.restarts == 1 and worst < 0.9
    finally:
        cam.stop()


def test_hung_camera_process_is_restarted(tmp_path, monkeypatch):
    monkeypatch.setattr(capture, "HUNG_S", 1.0)
    cam = camera(tmp_path, ONE_FRAME + "time.sleep(60)")
    cam.start()
    try:
        read_until(cam, lambda f: f is not None)
        read_until(cam, lambda f: f is not None)
        assert cam.restarts == 1
        time.sleep(0.2)
        assert cam._seq != -1  # the replaced process's reader did not end the new stream
    finally:
        cam.stop()


def test_camera_program_missing_at_restart_does_not_raise(tmp_path, monkeypatch):
    monkeypatch.setattr(capture, "RESTART_BACKOFF_S", 0.1)
    cam = camera(tmp_path, "pass")
    cam.start()
    cam._cmd = [str(tmp_path / "gone")]
    read_until(cam, lambda f: cam.restarts >= 2)
    cam.stop()


# --- storage ----------------------------------------------------------------------------------------------------
class NoDisk(Profiles):
    def save(self, prof):
        raise PermissionError("read-only")


def test_monitor_starts_and_learns_in_memory_without_a_writable_profile_folder(tmp_path):
    d = Driver(Monitor(alarm=FakeGru()), NoDisk(tmp_path), "An", False, source="test")
    assert d.profile["name"] == "An"
    d._update("An", {"A1": 1})
    assert d.bandit.updates == 1


def test_profile_folder_that_cannot_be_made(tmp_path):
    (tmp_path / "file").write_text("x")
    pr = Profiles(tmp_path / "file" / "profiles")
    assert Driver(Monitor(alarm=FakeGru()), pr, "An", False, source="test").profile["name"] == "An"


def test_name_clash_at_boot_starts_and_leaves_the_other_file_alone(tmp_path):
    pr = Profiles(tmp_path)
    pr.save({"name": "An Nguyen", "trips": 7})
    d = Driver(Monitor(alarm=FakeGru()), pr, "An_Nguyen", False, source="test")
    d._update("An_Nguyen", {"A1": 1})
    d._save_profile()
    assert pr.load("An Nguyen") == {"name": "An Nguyen", "trips": 7}


def test_say_survives_a_full_disk(monkeypatch):
    class Full:
        def write(self, s):
            raise OSError(28, "No space left on device")

        def flush(self):
            pass
    monkeypatch.setattr(sys, "stdout", Full())
    say("x")


# --- the whole program -------------------------------------------------------------------------------------------
@pytest.mark.parametrize("sig,ignored", [(signal.SIGHUP, False), (signal.SIGHUP, True)])
def test_closed_terminal_ends_the_app_cleanly_but_nohup_is_respected(sig, ignored, tmp_path):
    code = ("import os,signal,sys,threading,time\n"
            f"signal.signal(signal.SIGHUP, signal.{'SIG_IGN' if ignored else 'SIG_DFL'})\n"
            "import wakeguard.app as app, wakeguard.vision.capture as cap, numpy as np\n"
            "from pathlib import Path\n"
            f"P = app.Profiles; app.Profiles = lambda: P(Path({str(tmp_path)!r}))\n"  # never the real folder
            "class Cam:\n"
            "    def start(self): threading.Timer(1.0, os.kill, (os.getpid(), signal.SIGHUP)).start()\n"
            "    def read(self): time.sleep(.03); return cap.Frame(rgb=np.zeros((48,64,3),np.uint8), t_grab_ns=0)\n"
            "    def stop(self): print('camera stopped')\n"
            "app.open_source = lambda *a, **k: Cam()\n"
            "sys.argv = ['app', '--no-web', '--seconds', '4']\n"
            "t = time.monotonic(); app.main(); print('ran', time.monotonic() - t)\n")
    r = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, timeout=60,
                       cwd=os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    assert r.returncode == 0 and "camera stopped" in r.stdout, r.stderr[-800:]
    assert (float(r.stdout.split("ran ")[1]) > 3.5) == ignored
    assert list(tmp_path.glob("*.json"))



def test_stop_signal_while_l3_sounds_silences_the_buzzer(tmp_path):
    code = ("import os,signal,sys,threading,time,types\n"
            "import wakeguard.app as app, wakeguard.vision.capture as cap, numpy as np\n"
            "from pathlib import Path\n"
            "sys.path.insert(0, 'tests'); from test_review_fixes import face\n"
            f"P = app.Profiles; app.Profiles = lambda: P(Path({str(tmp_path)!r}))\n"
            "class Cam:\n"
            "    def start(self): threading.Timer(5.0, stop).start()\n"
            "    def read(self): time.sleep(.03); return cap.Frame(rgb=np.zeros((48,64,3),np.uint8), t_grab_ns=0)\n"
            "    def stop(self): print('at camera stop', out.driver.buzzer)\n"
            "class Face:\n"
            "    def __init__(self, **k): pass\n"
            "    def detect(self, img): return types.SimpleNamespace(landmarks=None, found=False, blendshapes=None)\n"
            "    def close(self): pass\n"
            "out = app.Annunciator(app.MockDriver())\n"
            "def stop(): print('before', out.driver.buzzer); os.kill(os.getpid(), signal.SIGTERM)\n"
            "app.open_source = lambda *a, **k: Cam(); app.FaceOnnx = Face; app.Annunciator = lambda: out\n"
            "app.face_inputs = lambda r: face(closed=True)\n"
            "sys.argv = ['app', '--no-web', '--seconds', '20']; app.main(); print('led', out.driver.led)\n")
    r = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, timeout=60,
                       cwd=os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    assert r.returncode == 0, r.stderr[-800:]
    assert "before True" in r.stdout and "at camera stop False" in r.stdout and "led off" in r.stdout

# --- yawns --------------------------------------------------------------------------------------------------------
def test_no_face_is_shown_and_heard_over_a_yawn_message():
    from wakeguard.rules.arbiter import Arbiter
    a = Arbiter()
    assert a.step(0.0, State.MONITORING, yawn_onset=3).kind == "yawn"
    c = a.step(12.0, State.DEGRADED, no_face=True, no_face_onset=True)
    assert (c.kind, c.chime) == ("no_face", "notice")
    assert a.step(13.0, State.MONITORING).kind == "yawn"  # the face is back, the message goes on


def test_new_driver_starts_with_no_yawns_and_keeps_their_own_settings():
    mon = Monitor(alarm=FakeGru())
    r = mon.rules
    r.yawn.times, r.yawn.need, r.distraction.need_s = [1.0, 2.0], 5, 2.0
    mon.start(0.0)
    mon.recalibrate(3.0, new_driver=True)
    assert (mon.rules.yawn.count(3.0), mon.rules.yawn.need, mon.rules.distraction.need_s) == (0, 5, 2.0)


# --- faults and lost faces (2026-12-25, list C) ----------------------------------------------------------------------
def test_broken_buzzer_stays_a_fault_when_frames_arrive():
    mon = Monitor(alarm=FakeGru())
    mon.start(0.0, self_test_ok=False, reason="LED/buzzer driver", outputs_ok=False)
    mon.sm.camera_back(0.1)
    o = mon.step(0.1, face(), 640, 480)
    assert o.state == "FAULT" and o.command.kind == "fault" and "còi" in o.command.message
    mon.recalibrate(1.0)  # the button on the phone cannot clear it either
    assert mon.sm.state == State.FAULT


def test_camera_that_starts_late_recovers():
    mon = Monitor(alarm=FakeGru())
    mon.start(0.0, self_test_ok=False, reason="no camera frame in 3 s")
    mon.sm.camera_back(5.0)
    assert mon.sm.state == State.CALIBRATING


def test_device_page_blames_the_buzzer_not_the_camera():
    mon = Monitor(alarm=FakeGru())
    mon.start(0.0, self_test_ok=False, reason="LED/buzzer driver", outputs_ok=False)
    sh = Shared()
    sh.set_outputs(False, simulated=False)
    sh.publish(mon.step(0.1, face(), 640, 480), fps=12.0, ms=10.0, muted=False, profile="An", calib_progress=0.0)
    status = {i["id"]: i["status"] for i in sh.device()}
    assert (status["camera"], status["outputs"]) == ("ok", "fail")


def test_no_face_is_shown_and_heard_over_an_l1_message():
    from wakeguard.rules.arbiter import Arbiter
    a = Arbiter()
    assert a.step(0.0, State.MONITORING, l1_onset=True).kind == "drowsy"
    c = a.step(12.0, State.DEGRADED, no_face=True, no_face_onset=True)
    assert (c.kind, c.chime) == ("no_face", "notice")
    assert a.step(13.0, State.DEGRADED, slow=True).kind == "drowsy"  # slow processing stays below L1
    assert a.step(14.0, State.MONITORING).kind == "drowsy"


def test_leaving_the_seat_while_looking_away_ends_the_distraction_beep():
    r = Monitor(alarm=FakeGru()).rules
    r.sm.go(0, State.SELF_TEST)
    r.sm.self_test_done(0, True)
    r.sm.calibration_done(0)
    r.distraction_alerts = True
    away = np.zeros(13)
    away[8:10], away[11] = 0.3, 40.0
    outs = [r.step(i / 12, away if i < 48 else None, 0.0) for i in range(12 * 20)]
    assert outs[12 * 8].command.kind == "distracted"  # a short loss still counts as looking away
    first = next(o for o in outs if "no_face" in o.onsets)
    assert (first.command.kind, first.command.chime) == ("no_face", "notice")
    assert outs[-1].command.kind == "no_face"


def test_each_new_camera_fault_beeps_but_not_more_than_every_5_min():
    from wakeguard.rules.arbiter import Arbiter
    a = Arbiter()

    def fault(t):
        c = a.step(t, State.FAULT).chime, a.step(t + 1, State.FAULT).chime
        a.step(t + 2, State.MONITORING)
        return c
    assert [fault(t) for t in (0, 60, 400)] == [("fault", None), (None, None), ("fault", None)]


def test_web_refuses_a_clashing_name_and_a_body_that_is_not_an_object(tmp_path):
    from wakeguard.web.server import create_app
    sh, pr = Shared(), Profiles(tmp_path)
    pr.save(pr.load("An Nguyen"))
    c = create_app(sh, pr, log_dir=tmp_path).test_client()
    r = c.post("/api/action", json={"action": "select_profile", "name": "An_Nguyen"})
    assert r.status_code == 400 and "An Nguyen" in r.get_json()["error"]
    for name in ("An Nguyen", "Binh"):
        assert c.post("/api/action", json={"action": "select_profile", "name": name}).status_code == 200
    for body in ([1], "x", 5):
        assert c.post("/api/action", json=body).status_code == 400
    assert [x["name"] for x in sh.take_actions()] == ["An Nguyen", "Binh"]


# --- outputs that cannot be opened (C14) ------------------------------------------------------------------------------
@pytest.mark.parametrize("model,error,ok", [
    ("Raspberry Pi 4 Model B Rev 1.5\0", RuntimeError("no access to GPIO"), False),
    ("Raspberry Pi 4 Model B Rev 1.5\0", ImportError("No module named RPi"), False),
    ("Raspberry Pi 4 Model B Rev 1.5\0", PermissionError(13, "/dev/gpiomem"), False),
    (None, ImportError("No module named RPi"), True)])
def test_gpio_that_does_not_open_fails_the_self_test_on_a_pi_only(model, error, ok, tmp_path, monkeypatch, capsys):
    from wakeguard.io import hal

    def refuse(*a, **k):
        raise error
    path = tmp_path / "model"
    if model:
        path.write_text(model)
    monkeypatch.setattr(hal, "PI_MODEL", path)
    monkeypatch.setattr(hal, "GpioDriver", refuse)
    a = Annunciator()
    assert a.self_test() is ok
    a.update(1.0, Command("sleep", "red", "sleep", mutable=False))  # the program can go on and show the fault
    assert (str(error) in capsys.readouterr().out) is not ok
