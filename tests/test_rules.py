"""Unit tests of the alert rules, state machine and arbiter on synthetic frames (12 fps, t in seconds)."""
from __future__ import annotations

import numpy as np
import pytest

from wakeguard import config as C
from wakeguard.monitor import Rules
from wakeguard.rules.arbiter import Arbiter
from wakeguard.rules.closure import ClosureTracker
from wakeguard.rules.distraction import Distraction
from wakeguard.rules.drowsiness import L1Arm, L1Params
from wakeguard.rules.health import Health
from wakeguard.rules.microsleep import Microsleep
from wakeguard.state_machine import State, StateMachine

FPS = C.FPS
BASE = np.array([0.1, 0.1, 0, 0, 0, 0, 0, 0, 0.30, 0.30, 0.0, 0.0, 0.0])


def frame(closed=False, yaw=0.0, pitch=0.0):
    r = BASE.copy()
    if closed:
        r[[0, 1]] = 0.7
        r[[8, 9]] = 0.10
    r[10], r[11] = pitch, yaw
    return r


def t_of(i):
    return i / FPS


# --- closure ------------------------------------------------------------------------------------------------------
def test_closure_counts_frames_like_reference():
    c = ClosureTracker()
    c.set_baseline_from_raw(BASE)
    durs = [c.step(t_of(i), frame(closed=i >= 12)) for i in range(48)]
    assert durs[11] == 0.0
    assert durs[12] == pytest.approx(1 / FPS)          # first closed frame
    assert durs[12 + 23] == pytest.approx(24 / FPS)    # 24 closed frames = 2.0 s


def test_closure_is_relative_to_driver():
    c = ClosureTracker()
    half = BASE.copy()
    half[[0, 1]] = 0.35   # blink up by 0.25 only: not closed with delta 0.3
    half[[8, 9]] = 0.15
    c.set_baseline_from_raw(BASE)
    assert not c.is_closed(half)
    assert c.is_closed(frame(closed=True))
    assert not c.is_closed(None)


def closed_then(*rest):
    """20 closed frames, then `rest` (None = no face). Returns the tracker and the duration after each of `rest`."""
    c = ClosureTracker()
    c.set_baseline_from_raw(BASE)
    for i in range(20):
        c.step(t_of(i), frame(closed=True))
    return c, [c.step(t_of(20 + i), r) for i, r in enumerate(rest)]


def test_lost_face_breaks_closure_after_half_a_second():
    c, d = closed_then(*[None] * 7, frame(closed=True))
    assert d[5] == pytest.approx(20 / FPS)                               # 6 frames = 0.5 s: paused
    assert d[6] == 0.0                                                   # longer: broken
    assert d[7] == pytest.approx(1 / FPS)                                # a new run


def test_short_face_loss_pauses_closure():
    c, d = closed_then(None, frame(closed=True))
    assert d == pytest.approx([20 / FPS, 22 / FPS])


def test_eyes_open_after_a_short_face_loss_end_the_run():
    assert closed_then(None, frame())[1][1] == 0.0


def test_nothing_fires_while_the_face_is_lost():
    c, m = ClosureTracker(), Microsleep()
    c.set_baseline_from_raw(BASE)
    ev = []
    for i in range(29):
        raw = frame(closed=True) if i < 23 else None  # 1.92 s closed, then no face
        d = c.step(t_of(i), raw)
        ev += m.step(t_of(i), raw is not None, c.closed, d)
    assert ev == []


def test_l3_fires_despite_single_lost_frames():
    c, m = ClosureTracker(), Microsleep()
    c.set_baseline_from_raw(BASE)
    ev = []
    for i in range(60):
        raw = None if i % 18 == 17 else frame(closed=True)  # a lost frame every 1.5 s
        d = c.step(t_of(i), raw)
        ev += m.step(t_of(i), raw is not None, c.closed, d)
    assert ev[:2] == ["L2", "L3"]


def test_time_without_frames_does_not_count_as_closed():
    c = ClosureTracker()
    c.set_baseline_from_raw(BASE)
    c.step(0.0, frame())
    assert c.step(6.0, frame(closed=True)) == pytest.approx(1 / FPS)  # a blink on the first frame after a stall
    assert c.step(6.0 + 1 / FPS, frame(closed=True)) == pytest.approx(2 / FPS)


# --- L2 / L3 --------------------------------------------------------------------------------------------------------
def run_micro(n_closed, n_open=0):
    c, m = ClosureTracker(), Microsleep()
    c.set_baseline_from_raw(BASE)
    ev, levels = [], []
    for i in range(n_closed + n_open):
        raw = frame(closed=i < n_closed)
        d = c.step(t_of(i), raw)
        ev += [(i, e) for e in m.step(t_of(i), True, c.closed, d)]
        levels.append(m.level)
    return ev, levels


def test_l2_fires_at_2s_not_before():
    ev, _ = run_micro(23)
    assert ev == []
    ev, _ = run_micro(24)
    assert ev == [(23, "L2")]


def test_l3_and_unresponsive():
    ev, _ = run_micro(72)
    assert [e for _, e in ev] == ["L2", "L3", "unresponsive"]
    assert dict((e, i) for i, e in ev)["L3"] == 35  # 36 frames = 3.0 s


def test_l2_holds_until_eyes_open_1s():
    _, lv = run_micro(30, 24)
    assert lv[29] == 2
    assert lv[30 + 10] == 2          # open < 1 s: still alerting
    assert lv[30 + 12] == 0          # open 1 s (13th open frame is 12/12 s after the first)


def test_l3_needs_2s_open():
    _, lv = run_micro(40, 30)
    assert lv[40 + 20] == 3
    assert lv[40 + 24] == 0


# --- L1 -------------------------------------------------------------------------------------------------------------
def test_l1_share_window_and_refractory():
    arm = L1Arm(L1Params(60.0, 2.0, 0.3), refractory_s=300.0)
    fires = [i for i in range(FPS * 400) if arm.step(t_of(i), True, 3.0 if (i % 10) < 4 else 0.0)]
    # 40% hot frames: fires as soon as half the window has a face (30 s), then every 300 s
    assert fires[0] == FPS * 30 - 1
    assert fires[1] - fires[0] == FPS * 300


def test_l1_needs_face_coverage():
    arm = L1Arm(L1Params(60.0, 2.0, 0.3))
    fired = [arm.step(t_of(i), i % 3 == 0, 5.0) for i in range(FPS * 120)]  # face 1/3 of the time
    assert not any(fired)


def test_l1_params_clamped_to_bounds():
    p = L1Params(10.0, 0.5, 0.9).clamped()
    assert (p.window_s, p.delta, p.share) == (60.0, 2.0, 0.5)


# --- distraction ------------------------------------------------------------------------------------------------------
def test_distraction_3s_with_short_gaps():
    d = Distraction()
    d.set_baseline_from_raw(BASE)
    onsets = []
    for i in range(FPS * 6):
        yaw = 0.0 if i in (12, 13) else 40.0   # 2 on-road frames (< 0.5 s) do not reset
        if d.step(t_of(i), frame(yaw=yaw)):
            onsets.append(i)
    assert onsets == [FPS * 3 - 1 + 2]


def test_distraction_looks_down_not_up():
    # features.pose_deg: the nose dropping raises the pitch (synthetic rotation; "head drop" scene on the Pi, +27 deg)
    down, up = Distraction(), Distraction()
    for d in (down, up):
        d.set_baseline_from_raw(BASE)
    for i in range(48):
        down.step(t_of(i), frame(pitch=30.0))
        up.step(t_of(i), frame(pitch=-30.0))
    assert down.active and not up.active


def test_pitch_sign_of_the_pose_function():
    from wakeguard.vision.features import pose_deg
    a = np.radians(30)
    m = np.eye(4)
    m[:3, :3] = [[1, 0, 0], [0, np.cos(a), -np.sin(a)], [0, np.sin(a), np.cos(a)]]
    assert (m[:3, :3] @ [0, 0, 1])[1] < 0                       # y is up: this turn drops the nose
    assert pose_deg(m.reshape(1, 16))[0, 0] == pytest.approx(30)


def test_distraction_clears_after_1s_on_road():
    d = Distraction()
    d.set_baseline_from_raw(BASE)
    for i in range(FPS * 4):
        d.step(t_of(i), frame(pitch=30.0))
    assert d.active
    for i in range(FPS * 4, FPS * 4 + FPS + 1):
        d.step(t_of(i), frame())
    assert not d.active


# --- health / state machine / arbiter ---------------------------------------------------------------------------------
def test_no_face_after_10s():
    h = Health()
    ev = [(i, e) for i in range(FPS * 12) for e in h.step(t_of(i), i < FPS)]
    assert ("no_face" in [e for _, e in ev])
    i_nf = [i for i, e in ev if e == "no_face"][0]
    assert t_of(i_nf) - t_of(FPS - 1) > 10.0


def test_slow_fps_degrades():
    h = Health()
    ev = [e for i in range(60) for e in h.step(i * 0.2, True)]  # 5 fps
    assert "slow" in ev


def test_state_machine_rejects_illegal_jump():
    sm = StateMachine()
    with pytest.raises(ValueError):
        sm.go(0.0, State.MONITORING)


def test_fault_returns_to_previous_mode():
    sm = StateMachine()
    sm.go(0, State.SELF_TEST)
    sm.self_test_done(0, True)
    sm.camera_stall(1)
    sm.camera_back(2)
    assert sm.state == State.CALIBRATING
    sm.calibration_done(3)
    sm.camera_stall(4)
    sm.camera_back(5)
    assert sm.state == State.MONITORING


def test_arbiter_l2_beats_everything_and_ignores_mute():
    a = Arbiter()
    c = a.step(0, State.FAULT, l2l3_level=2, distracted=True, l1_onset=True, no_face=True, muted=True)
    assert (c.kind, c.pattern, c.mutable) == ("microsleep", "microsleep", False)


def test_arbiter_l1_chime_respects_mute_and_display_holds():
    a = Arbiter()
    c = a.step(0, State.MONITORING, l1_onset=True, muted=True)
    assert c.kind == "drowsy" and c.chime is None
    assert a.step(100, State.MONITORING).kind == "drowsy"
    assert a.step(C.L1_DISPLAY_S + 1, State.MONITORING).kind == "ok"
    a.step(400, State.MONITORING, l1_onset=True)
    a.acknowledge_l1()
    assert a.step(401, State.MONITORING).kind == "ok"


def test_arbiter_fault_beeps_once_per_journey():
    a = Arbiter()
    chimes = [a.step(t, State.FAULT).chime for t in range(5)]
    assert chimes == ["fault", None, None, None, None]


def test_rules_l2_runs_during_calibration_but_l1_does_not():
    r = Rules()
    r.sm.go(0, State.SELF_TEST)
    r.sm.self_test_done(0, True)
    ev = []
    for i in range(FPS * 3):
        ev += r.step(t_of(i), frame(closed=True), ema=9.0).onsets
    assert "L2" in ev and not any(e.startswith("L1") for e in ev)


def test_rules_no_face_degrades_after_calibration():
    r = Rules()
    r.sm.go(0, State.SELF_TEST)
    r.sm.self_test_done(0, True)
    r.sm.calibration_done(0)
    out = None
    for i in range(FPS * 12):
        out = r.step(t_of(i), None, None)
    assert out.state == "DEGRADED" and out.command.kind == "no_face"
    out = r.step(t_of(FPS * 12), frame(), 0.0)
    assert out.state == "MONITORING"


def test_distraction_is_logged_but_silent_while_experimental(monkeypatch):
    monkeypatch.setattr(C, "DISTRACTION_ALERTS", False)
    r = Rules()
    r.sm.go(0, State.SELF_TEST)
    r.sm.self_test_done(0, True)
    r.sm.calibration_done(0)
    r.set_baseline(BASE)
    outs = [r.step(t_of(i), frame(yaw=40.0), 0.0) for i in range(FPS * 4)]
    assert any("distraction" in o.onsets for o in outs) and outs[-1].distracted
    assert all(o.command.kind == "ok" for o in outs)


def test_distraction_alerts_when_enabled(monkeypatch):
    monkeypatch.setattr(C, "DISTRACTION_ALERTS", True)
    r = Rules()
    r.sm.go(0, State.SELF_TEST)
    r.sm.self_test_done(0, True)
    r.sm.calibration_done(0)
    r.set_baseline(BASE)
    outs = [r.step(t_of(i), frame(yaw=40.0), 0.0) for i in range(FPS * 4)]
    assert outs[-1].command.kind == "distracted" and not outs[-1].command.mutable
