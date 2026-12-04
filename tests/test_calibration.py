"""Acceptance tests for task C1 (docs/SPEC.md "C1. Calibration, quality-gated").

Written by the reviewer before the task; read-only for the coding session. The whole file is skipped until
`wakeguard/calibration/session.py` exists.

Contract fixed here:
- `CalibrationSession()`; `add(t, raw13 | None, brightness, eye_px | None)` once per frame (raw13 = the 13 raw features,
  `wakeguard/vision/features.RAW_NAMES` order; eye_px = inter-ocular distance in pixels).
- Properties: `progress` (good seconds / CALIB_GOOD_S, 0..1), `done`, `failed`, `failed_reason` (one of no_face,
  too_far, head_moving, eyes_closed, bad_light), `message` (Vietnamese, for the app), `gates` (dict gate -> bool for
  the last frame: face, size, steady, eyes_open, light), `good` (bool per frame added), `baseline()` -> (13,) median of
  the good frames.
- Config: `CALIB_GOOD_S` = 20, `CALIB_MAX_S` = 60, `CALIB_MIN_EYE_PX` (measured on own sessions).
- `GruAlarm.set_offset(z_all, good)`: offset = per-model median of z over good frames only.
- `FrameOut` gains `calib_progress`, `calib_gates`, `calib_failed_reason`.
"""
from __future__ import annotations

import numpy as np
import pytest

pytest.importorskip("wakeguard.calibration.session")

from wakeguard import config as C  # noqa: E402
from wakeguard.calibration.session import CalibrationSession  # noqa: E402

FPS = C.FPS
OPEN = np.array([0.10, 0.10, 0, 0, 0, 0, 0, 0, 0.30, 0.30, -8.0, 5.0, 1.0])  # eyes open, steady pose
BIG = 4 * C.CALIB_MIN_EYE_PX  # a face clearly large enough
OK_LIGHT = 120.0


def closed(r):
    r = r.copy()
    r[[0, 1]] = 0.70
    r[[8, 9]] = 0.10
    return r


def turned(r, yaw=45.0):
    r = r.copy()
    r[11] = yaw
    return r


def run(feed, seconds=C.CALIB_MAX_S + 5):
    """feed(i) -> (raw13 | None, brightness, eye_px | None); stops when done or failed."""
    cal = CalibrationSession()
    for i in range(int(seconds * FPS)):
        raw, light, eye = feed(i)
        cal.add(i / FPS, raw, light, eye)
        if cal.done or cal.failed:
            return cal, i / FPS
    return cal, seconds


def test_constants():
    assert C.CALIB_GOOD_S == 20 and C.CALIB_MAX_S == 60 and C.CALIB_MIN_EYE_PX > 0


def test_progress_counts_only_good_frames():
    cal, t_end = run(lambda i: (None, OK_LIGHT, None) if i < 5 * FPS else (OPEN, OK_LIGHT, BIG))
    assert cal.done and not cal.failed
    assert abs(t_end - 25.0) <= 0.5  # 5 s without a face do not count, then 20 good seconds
    assert cal.progress == pytest.approx(1.0)


def test_progress_while_running():
    cal = CalibrationSession()
    for i in range(10 * FPS):
        cal.add(i / FPS, OPEN, OK_LIGHT, BIG)
    assert cal.progress == pytest.approx(0.5, abs=0.03) and not cal.done
    assert cal.gates == {"face": True, "size": True, "steady": True, "eyes_open": True, "light": True}


def test_blinks_do_not_enter_the_baseline():
    # 60 % of frames eyes closed: the median of ALL frames would be the closed value; of good frames, the open one
    cal, _ = run(lambda i: ((closed(OPEN) if i % 5 < 3 else OPEN), OK_LIGHT, BIG))
    assert cal.done
    b = cal.baseline()
    assert b[0] == pytest.approx(0.10) and b[8] == pytest.approx(0.30)
    assert not cal.good.all() and cal.good.any()


def test_head_turns_do_not_enter_the_baseline():
    # 30 % glances away (a minority, so the running median stays on the straight pose)
    cal, _ = run(lambda i: ((turned(OPEN) if i % 10 < 3 else OPEN), OK_LIGHT, BIG))
    assert cal.done
    assert cal.baseline()[11] == pytest.approx(5.0)


@pytest.mark.parametrize("feed,reason", [
    (lambda i: (OPEN, 20.0, BIG), "bad_light"),
    (lambda i: (None, OK_LIGHT, None), "no_face"),
    (lambda i: (OPEN, OK_LIGHT, C.CALIB_MIN_EYE_PX / 4), "too_far"),
    (lambda i: (closed(OPEN), OK_LIGHT, BIG), "eyes_closed"),
    (lambda i: (turned(OPEN, yaw=(40.0 if (i // 6) % 2 else -40.0)), OK_LIGHT, BIG), "head_moving"),
])
def test_timeout_names_the_main_failing_gate(feed, reason):
    cal, t_end = run(feed)
    assert cal.failed and not cal.done
    assert abs(t_end - C.CALIB_MAX_S) <= 0.5
    assert cal.failed_reason == reason
    assert isinstance(cal.message, str) and cal.message.strip()


def test_gru_offset_from_good_frames_only():
    from wakeguard.model.gru_alarm import GruAlarm
    alarm = GruAlarm(str(C.MODELS_DIR / "eye_gru_v3"))
    n_models = len(alarm.sess)
    z = np.zeros((100, n_models), np.float32)
    z[:40] = 5.0          # e.g. frames with a blink or a turned head
    good = np.ones(100, bool)
    good[:40] = False
    alarm.set_offset(z, good)
    assert alarm.offset is not None and np.allclose(alarm.offset, 0.0)
    with pytest.raises(ValueError):
        alarm.set_offset(z, np.zeros(100, bool))


def test_frameout_carries_calibration_status():
    from wakeguard.monitor import FrameOut
    out = FrameOut(t=0.0, state="CALIBRATING", face=True)
    assert hasattr(out, "calib_progress") and hasattr(out, "calib_gates") and hasattr(out, "calib_failed_reason")
