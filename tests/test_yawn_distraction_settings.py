"""Yawn count rule, per-driver distraction time and yawn count (settings added 2026-12-21)."""
from __future__ import annotations

import numpy as np
import pytest

from wakeguard import config as C
from wakeguard.events import trips
from wakeguard.monitor import Rules
from wakeguard.rules.distraction import Distraction
from wakeguard.rules.yawn import Yawn
from wakeguard.state_machine import State
from wakeguard.web.state import Shared

FPS = C.FPS
BASE = np.array([0.1, 0.1, 0, 0, 0, 0, 0, 0, 0.30, 0.30, 0.0, 0.0, 0.0])


def feed(rule: Yawn, t0: float, jaws) -> tuple[list[str], float]:
    ev, t = [], t0
    for j in jaws:
        ev += rule.step(t, j)
        t += 1 / FPS
    return ev, t


def yawn(seconds=2.0):
    return [0.7] * int(seconds * FPS) + [0.0] * FPS  # open, then closed 1 s


def test_one_long_yawn_counts_once_even_with_a_dip():
    y = Yawn(need=5)
    ev, _ = feed(y, 0.0, [0.7] * 20 + [0.1] + [0.7] * 30 + [0.0] * FPS)
    assert ev == ["yawn"]


def test_talking_bursts_do_not_count():
    y = Yawn(need=2)
    ev, _ = feed(y, 0.0, ([0.6] * 6 + [0.05] * 4) * 60)  # 0.5 s open, 0.33 s closed, for ~50 s
    assert ev == []


def test_need_yawns_give_one_alert_then_refractory():
    y = Yawn(need=3)
    ev, t = feed(y, 0.0, yawn() * 3)
    assert ev.count("yawn") == 3 and ev.count("yawn_alert") == 1 and y.alert_n == 3
    ev, t = feed(y, t, yawn() * 3)  # inside the 10-min refractory: counted, no alert
    assert ev.count("yawn") == 3 and "yawn_alert" not in ev


def test_old_yawns_leave_the_window():
    y = Yawn(need=2)
    ev, t = feed(y, 0.0, yawn())
    ev2, _ = feed(y, t + C.YAWN_WINDOW_S + 1, yawn())
    assert "yawn_alert" not in ev + ev2


def test_face_lost_ends_an_opening():
    y = Yawn(need=5)
    ev, _ = feed(y, 0.0, [0.7] * 6 + [None] * 3 + [0.7] * 6 + [0.0] * FPS)  # 0.5 s + 0.5 s, never 1 s
    assert ev == []


@pytest.mark.parametrize("bad", [0, 1, 6, 2.5, None, "3"])
def test_yawn_count_only_from_choices(bad):
    with pytest.raises((ValueError, TypeError)):
        Yawn(need=bad)


@pytest.mark.parametrize("bad", [0.0, 1.0, 6.0, 60.0, None])
def test_distraction_time_only_from_choices(bad):
    with pytest.raises((ValueError, TypeError)):
        Distraction(need_s=bad)


@pytest.mark.parametrize("need", C.DISTRACT_S_CHOICES)
def test_distraction_fires_at_the_drivers_time(need):
    d = Distraction(need_s=need)
    off = np.zeros(13)
    off[11] = 40.0
    fired = [d.step(i / FPS, off) for i in range(int(6 * FPS))]
    t_fire = fired.index(True) / FPS
    assert need - 1 / FPS - 1e-6 <= t_fire <= need + 1e-6


def monitoring_rules() -> Rules:
    r = Rules()
    r.sm.go(0, State.SELF_TEST)
    r.sm.self_test_done(0, True)
    r.sm.calibration_done(0)
    r.set_baseline(BASE)
    return r


def test_yawn_alert_is_soft_and_mutable():
    r = monitoring_rules()
    r.yawn.need = 2
    outs, t = [], 0.0
    for j in yawn() * 2:
        outs.append(r.step(t, BASE, 0.0, jaw=j))
        t += 1 / FPS
    hit = [o for o in outs if "yawn_alert" in o.onsets]
    assert len(hit) == 1
    cmd = hit[0].command
    assert cmd.kind == "yawn" and cmd.led == "yellow" and cmd.chime == "yawn" and cmd.mutable
    assert "2 lần" in cmd.message and hit[0].yawn_alert_n == 2
    muted = monitoring_rules()
    muted.yawn.need = 2
    t = 0.0
    chimes = []
    for j in yawn() * 2:
        chimes.append(muted.step(t, BASE, 0.0, muted=True, jaw=j).command.chime)
        t += 1 / FPS
    assert not any(chimes)


def test_microsleep_beats_yawn():
    r = monitoring_rules()
    r.yawn.need = 2
    t = 0.0
    for j in yawn() * 2:
        r.step(t, BASE, 0.0, jaw=j)
        t += 1 / FPS
    closed = BASE.copy()
    closed[[0, 1]], closed[[8, 9]] = 0.7, 0.10
    out = None
    for _ in range(int(2.5 * FPS)):
        out = r.step(t, closed, 0.0, jaw=0.0)
        t += 1 / FPS
    assert out.command.kind == "microsleep"


def test_yawns_not_counted_during_calibration():
    r = Rules()
    r.sm.go(0, State.SELF_TEST)
    r.sm.self_test_done(0, True)
    ev, t = [], 0.0
    for j in yawn() * 4:
        ev += r.step(t, BASE, None, jaw=j).onsets
        t += 1 / FPS
    assert "yawn" not in ev


def test_alert_levels_keep_old_trip_ids():
    assert trips.alert_level("distraction", "A2") is None  # logged only
    assert trips.alert_level("distraction_alert", "A2") == "distraction"
    assert trips.alert_level("yawn_alert", "A2") == "yawn" and trips.alert_level("yawn", "A2") is None


@pytest.mark.parametrize("info", [{}, {"distraction_s": 10}, {"distraction_s": True}, {"distraction_alert": 1}, {"yawn_count": 3.0},
                                  {"yawn_count": 9}, {"other": 1}])
def test_set_rules_action_is_validated(info):
    with pytest.raises(ValueError):
        Shared().post("set_rules", **info)


def test_set_rules_action_accepts_choices():
    s = Shared()
    s.post("set_rules", distraction_s=4, yawn_count=2)
    s.post("set_rules", distraction_s=2.0)
    s.post("set_rules", distraction_alert=False)


@pytest.mark.parametrize("on", [False, True])
def test_distraction_alert_is_the_drivers_choice(on):
    r = monitoring_rules()
    assert r.distraction_alerts is False  # silent until the driver turns it on
    r.distraction_alerts = on
    off = BASE.copy()
    off[11] = 40.0
    outs = [r.step(i / FPS, off, 0.0) for i in range(4 * FPS)]
    onsets = [e for o in outs for e in o.onsets]
    assert "distraction" in onsets and ("distraction_alert" in onsets) is on
    assert outs[-1].command.kind == ("distracted" if on else "ok")


def test_settings_survive_restart_and_belong_to_one_driver(tmp_path, monkeypatch):
    from wakeguard.driver import Driver
    from wakeguard.monitor import Monitor
    from wakeguard.web.state import Profiles

    class Alarm:
        s = last_z = None

        def reset(self):
            pass

    monkeypatch.setattr(C, "LOG_DIR", tmp_path / "logs")
    pro = Profiles(tmp_path / "p")

    def new():
        m = Monitor(alarm=Alarm())
        m.start(0.0)
        return Driver(m, pro, "An", muted=False, source="test")

    def chosen(d):
        s = d.rules_settings()
        return s["distraction_alert"], s["distraction_s"], s["yawn_count"]

    new().apply(1.0, {"action": "set_rules", "distraction_alert": True, "distraction_s": 5, "yawn_count": 2})
    d = new()
    assert chosen(d) == (True, 5.0, 2)
    d.apply(2.0, {"action": "select_profile", "name": "Binh"})
    assert chosen(d) == (False, 3.0, 3)
    prof = pro.load("An")
    prof["rules"] = {"distraction_alert": "yes", "distraction_s": 60, "yawn_count": "x"}
    pro.save(prof)
    assert chosen(new()) == (False, 3.0, 3)
