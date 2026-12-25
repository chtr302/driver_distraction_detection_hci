"""A trip = monitoring. Before "Bắt đầu chuyến" the device is ready but silent; after "Kết thúc chuyến" it is again."""
from __future__ import annotations

import numpy as np
import pytest

from wakeguard import config as C
from wakeguard.driver import Driver
from wakeguard.monitor import Monitor
from wakeguard.state_machine import State
from wakeguard.web.state import Profiles, Shared

DT = 1.0 / C.FPS
OPEN = np.array([0.1, 0.1, 0, 0, 0, 0, 0, 0, 0.30, 0.30, 0.0, 0.0, 0.0])
CLOSED = np.array([0.9, 0.9, 0, 0, 0, 0, 0, 0, 0.05, 0.05, 0.0, 0.0, 0.0])


class NoGru:
    s = last_z = None

    def reset(self, *a, **k): ...
    def step(self, *a): ...


class Sim:
    """Drives Monitor.rules directly with raw features (no images)."""
    def __init__(self, tmp_path, monkeypatch, **boot):
        monkeypatch.setattr(C, "LOG_DIR", tmp_path / "logs")
        self.mon, self.t = Monitor(alarm=NoGru()), 0.0
        self.drv = Driver(self.mon, Profiles(tmp_path / "p"), "An", False, "test", np.random.default_rng(0))
        self.mon.start(0.0, wait=True, **boot)

    def run(self, seconds, raw):
        kinds = []
        for _ in range(round(seconds * C.FPS)):
            self.t += DT
            self.out = self.mon.rules.step(self.t, raw, None)
            kinds.append(self.out.command.kind)
        return kinds

    def do(self, action, **kw):
        self.drv.apply(self.t, {"action": action, **kw})

    def calibrated(self):
        self.mon.rules.set_baseline(OPEN)
        self.mon.sm.calibration_done(self.t)
        self.drv.start_trip(self.t)


@pytest.fixture()
def sim(tmp_path, monkeypatch):
    return Sim(tmp_path, monkeypatch)


def test_nothing_is_monitored_before_the_start_button(sim):
    assert sim.mon.sm.state == State.STANDBY
    assert set(sim.run(10, CLOSED)) == {"standby"}           # eyes closed in a parked car
    assert set(sim.run(15, None)) == {"standby"}             # empty seat: no "no face" beep
    c = sim.out.command
    assert c.chime is None and c.pattern == "silent" and c.led == "blue" and "Chưa giám sát" in c.message
    assert sim.drv.log is None


def test_start_calibrates_with_l2_l3_on(sim):
    sim.do("start_trip")
    assert sim.mon.sm.state == State.CALIBRATING
    kinds = sim.run(3.5, CLOSED)
    assert "microsleep" in kinds and kinds[-1] == "sleep"


def test_time_before_the_start_does_not_count(sim):
    sim.run(20, CLOSED)
    sim.do("start_trip")
    assert set(sim.run(1.5, CLOSED)) == {"calibrating"}
    sim.run(20, None)
    assert sim.out.command.kind == "no_face"


def test_end_goes_back_to_standby_and_a_new_trip_can_start(sim):
    sim.do("start_trip")
    sim.calibrated()
    sim.run(2, OPEN)
    sim.do("end_trip")
    assert sim.mon.sm.state == State.STANDBY and sim.drv.log is None
    assert set(sim.run(10, CLOSED)) == {"standby"}
    sim.do("start_trip")
    assert sim.mon.sm.state == State.CALIBRATING and not sim.mon.sm.calibrated


def test_end_cannot_silence_a_sounding_alarm(sim):
    sim.do("start_trip")
    sim.calibrated()
    sim.run(4, CLOSED)
    sim.do("end_trip")
    assert sim.drv.log is not None and sim.run(1, CLOSED)[-1] == "sleep"
    sim.run(5, OPEN)
    sim.do("end_trip")
    assert sim.mon.sm.state == State.STANDBY


def test_end_cannot_silence_an_l3_held_while_the_camera_is_dead(sim):
    sim.do("start_trip")
    sim.calibrated()
    sim.run(4, CLOSED)
    assert sim.mon.stalled(sim.t + 3, 3.0).kind == "sleep"
    sim.do("end_trip")
    assert sim.drv.log is not None
    assert sim.mon.stalled(sim.t + 100, C.L3_STALL_HOLD_S + 1).kind == "fault"
    sim.do("end_trip")                                        # camera still dead, nothing sounding: may end
    assert sim.drv.log is None
    sim.mon.sm.camera_back(sim.t + 101)
    assert sim.mon.sm.state == State.STANDBY and set(sim.run(2, OPEN)) == {"standby"}


def test_camera_fault_in_standby_is_shown_and_returns_to_standby(sim):
    c = sim.mon.stalled(5.0, 3.0)
    assert c.kind == "fault" and c.chime == "fault"
    sim.do("start_trip")                                      # refused: nothing to monitor with
    sim.mon.sm.camera_back(6.0)
    assert sim.mon.sm.state == State.STANDBY


def test_a_broken_buzzer_blocks_the_start(tmp_path, monkeypatch):
    sim = Sim(tmp_path, monkeypatch, self_test_ok=False, reason="LED/buzzer driver", outputs_ok=False)
    sim.do("start_trip")
    assert sim.mon.sm.state == State.FAULT and sim.run(1, OPEN)[-1] == "fault"


def test_choosing_a_driver_or_recalibrating_does_not_start_monitoring(sim):
    sim.do("select_profile", name="Binh")
    sim.do("recalibrate")
    assert sim.mon.sm.state == State.STANDBY and sim.drv.profile["name"] == "Binh"


def test_a_second_start_press_does_not_restart_calibration(sim):
    sim.do("start_trip")
    sim.calibrated()
    sim.do("start_trip")
    assert sim.mon.sm.state == State.MONITORING and sim.drv.log is not None


def test_web_accepts_the_action():
    sh = Shared()
    sh.post("start_trip")
    assert sh.take_actions() == [{"action": "start_trip"}]


def test_a_driver_is_new_until_the_first_finished_calibration(sim):
    assert sim.drv.is_new
    sim.do("start_trip")
    sim.do("end_trip")                                        # cancelled: explain again next time
    assert sim.drv.is_new
    sim.do("start_trip")
    sim.mon.base = OPEN
    sim.run(1, OPEN)
    sim.out.onsets.insert(0, "calibrated")
    sim.drv.note_frame(sim.out, 10.0)
    assert not sim.drv.is_new
    sim.do("select_profile", name="Binh")
    assert sim.drv.is_new
    sim.do("select_profile", name="An")                       # saved with the profile
    assert not sim.drv.is_new


def beeps(sim, seconds, raw):
    n = 0
    for _ in range(round(seconds * C.FPS)):
        sim.run(DT, raw)
        n += sim.out.command.chime == "notice"
    return n


def test_one_beep_reminds_a_seated_driver_to_start(sim):
    assert beeps(sim, 58, OPEN) == 0
    assert beeps(sim, 5, OPEN) == 1
    assert beeps(sim, 300, OPEN) == 0                         # once, not a nagging alarm
    assert beeps(sim, 15, None) == 0                          # got out ...
    assert beeps(sim, 65, OPEN) == 1                          # ... and came back


def test_no_reminder_for_an_empty_seat_a_passer_by_or_a_running_trip(sim):
    assert beeps(sim, 120, None) == 0
    assert beeps(sim, 20, OPEN) + beeps(sim, 100, None) == 0
    sim.do("start_trip")
    sim.calibrated()
    assert beeps(sim, 120, OPEN) == 0


def test_a_short_loss_of_the_face_does_not_restart_the_reminder(sim):
    assert beeps(sim, 40, OPEN) + beeps(sim, 5, None) == 0
    assert beeps(sim, 20, OPEN) == 1
