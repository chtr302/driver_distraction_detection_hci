"""T8: reinforcement learning in the product (wakeguard/learning/bandit.py and its wiring in wakeguard/app.py).

Contract: Thompson sampling only over DEFAULT_ARMS; reviews and eye closures move the per-driver posterior stored in
the profile; L2/L3 timing does not depend on the arm or on RL.
"""
from __future__ import annotations

import json

import numpy as np
import pytest

from wakeguard import config as C
from wakeguard.driver import Driver
from wakeguard.events import trips
from wakeguard.learning import bandit as B
from wakeguard.monitor import FrameOut, Monitor, Rules
from wakeguard.rules.arbiter import Command
from wakeguard.rules.drowsiness import DEFAULT_ARMS
from wakeguard.state_machine import State
from wakeguard.web.state import Profiles, Shared

BASE = np.array([0.1, 0.1, 0, 0, 0, 0, 0, 0, 0.30, 0.30, 0.0, 0.0, 0.0])


def rng(seed=0):
    return np.random.default_rng(seed)


# --- bandit -------------------------------------------------------------------------------------------------------
def test_arms_are_exactly_the_default_arms():
    assert tuple(B.Bandit(rng=rng()).arms) == tuple(DEFAULT_ARMS)


def test_sampling_respects_the_prior():
    b = B.Bandit(rng=rng(1))
    p = b.probs(20000)
    assert sum(p.values()) == pytest.approx(1.0, abs=1e-3)
    assert 0.6 < p["A2"] < 0.75  # A2 Beta(7,3) against three Beta(5,5): 67% (docs/design/feedback-learning.md)
    n = [b.sample() for _ in range(3000)]
    assert 0.6 < n.count("A2") / len(n) < 0.75
    assert all(n.count(a) > 0 for a in DEFAULT_ARMS)


def test_updates_move_the_posterior_the_right_way():
    b = B.Bandit(rng=rng())
    b.update({"A1": 1, "A2": -1})
    assert b.post["A1"] == [6, 5] and b.post["A2"] == [7, 4] and b.post["A3"] == [5, 5]
    assert b.updates == 1
    b.revert({"A1": 1, "A2": -1})
    assert b.post["A1"] == [5, 5] and b.post["A2"] == [7, 3]


def test_unknown_arms_are_never_learned_or_chosen():
    state = {"arms": {"A9": [1000, 1], "A1": [-3, "x"], "A3": [9, 2]}, "updates": 4}
    b = B.Bandit.from_dict(state, rng=rng())
    assert set(b.post) == set(DEFAULT_ARMS) and b.post["A3"] == [9, 2] and b.post["A1"] == [5, 5]
    b.update({"A9": 5})
    assert "A9" not in b.post
    assert {b.sample() for _ in range(500)} <= set(DEFAULT_ARMS)
    for broken in (None, [], "x", {"arms": 3}, {"updates": "?"}):
        assert B.Bandit.from_dict(broken, rng=rng()).post["A2"] == [7, 3]


def test_posterior_round_trips_through_the_profile_json(tmp_path):
    profiles = Profiles(tmp_path)
    prof = profiles.load("An")
    b = B.Bandit(rng=rng())
    b.update({"A4": 1})
    prof["bandit"] = b.to_dict()
    profiles.save(prof)
    back = B.Bandit.from_dict(profiles.load("An")["bandit"], rng=rng())
    assert back.post == b.post and back.updates == 1


# --- reward attribution ---------------------------------------------------------------------------------------------
ONSETS = [(100.0, "L1:A1"), (400.0, "L1:A2"), (710.0, "L1:A3")]  # relative to an alert at t = 400


def test_review_correct_rewards_arms_that_fired_within_300s():
    assert B.review_rewards(ONSETS, 400.0, "correct") == {"A1": 1, "A2": 1}  # A1 at -300 s in, A3 at +310 s out


def test_review_wrong_penalises_fired_and_rewards_silent():
    assert B.review_rewards(ONSETS, 400.0, "wrong") == {"A1": -1, "A2": -1, "A3": 1, "A4": 1}


def test_closure_looks_back_only():
    onsets = [(100.0, "L1:A1"), (250.0, "L1:A2"), (401.0, "L1:A3"), (90.0, "L1:A4")]
    assert B.closure_rewards(onsets, 400.0) == {"A1": 1, "A2": 1, "A3": -1, "A4": -1}


def test_parse_log_numbers_alerts_like_the_trip_reader():
    recs = [{"type": "trip_start", "active_arm": "A2"},
            {"type": "event", "t": 5.0, "events": ["L1:A1"]},
            {"type": "event", "t": 8.0, "events": ["L1:A2", "L2"]}]
    onsets, alerts = B.parse_log(recs)
    assert onsets == [(5.0, "L1:A1"), (8.0, "L1:A2")] and alerts == [(8.0, "L1"), (8.0, "L2")]


# --- wiring in the app ------------------------------------------------------------------------------------------------
class _Alarm:
    s = None

    def reset(self):
        pass


@pytest.fixture()
def env(tmp_path, monkeypatch):
    monkeypatch.setattr(C, "LOG_DIR", tmp_path / "logs")
    monkeypatch.setattr(C, "RL_ENABLED", True)
    mon = Monitor(alarm=_Alarm())
    mon.sm.go(0, State.SELF_TEST)
    mon.sm.self_test_done(0, True)
    mon.sm.calibration_done(0)
    mon.base = BASE
    profiles = Profiles(tmp_path / "profiles")
    return mon, profiles, Driver(mon, profiles, "An", False, "test", rng=rng(3))


def feed(drv, t, onsets=()):
    drv.note_frame(FrameOut(t=t, state="MONITORING", face=True, onsets=list(onsets),
                            command=Command("ok", "green")), 1.0)


def records(path):
    return [json.loads(x) for x in path.read_text(encoding="utf-8").splitlines()]


def of(path, type_):
    return [r for r in records(path) if r["type"] == type_]


def test_trip_start_chooses_an_arm_before_the_log_opens(env):
    mon, _, drv = env
    seen = set()
    for i in range(30):
        feed(drv, 10.0 * i, ["calibrated"])
        path = drv.log.path
        (choice,) = of(path, "rl_choice")
        assert choice["arm"] == mon.rules.drowsy.active == records(path)[0]["active_arm"]
        assert sum(choice["probs"].values()) == pytest.approx(1.0, abs=1e-3)
        seen.add(choice["arm"])
        assert drv.learning_status() == {"arm": choice["arm"], "probs": choice["probs"], "updates": 0}
        drv.end_trip()
    assert len(seen) > 1 and seen <= set(DEFAULT_ARMS)


def test_closure_onset_is_an_implicit_reward_once_per_alert(env):
    mon, profiles, drv = env
    feed(drv, 0.0, ["calibrated"])
    feed(drv, 100.0, ["L1:A1"])
    mon.rules.micro.level = 2
    feed(drv, 200.0, ["L2"])
    mon.rules.micro.level = 3
    feed(drv, 201.0, ["L3"])  # same closure alert: not counted twice
    (up,) = of(drv.log.path, "rl_update")
    assert up["reason"] == "closure" and up["arms"] == {"A1": 1, "A2": -1, "A3": -1, "A4": -1}
    saved = profiles.load("An")["bandit"]
    assert saved["updates"] == 1 and saved["arms"]["A1"] == [6, 5] and saved["arms"]["A2"] == [7, 4]
    mon.rules.micro.level = 0
    feed(drv, 210.0)
    mon.rules.micro.level = 3
    feed(drv, 220.0, ["L3"])  # a new alert whose first onset is L3
    assert len(of(drv.log.path, "rl_update")) == 2


def start_trip_with_l1(drv, mon):
    feed(drv, 0.0, ["calibrated"])
    arm = mon.rules.drowsy.active
    other = next(a for a in DEFAULT_ARMS if a != arm)
    feed(drv, 100.0, [f"L1:{arm}"])
    return arm, other, drv.log.path


def test_review_during_trip_waits_for_the_300s_window(env):
    mon, _, drv = env
    arm, other, path = start_trip_with_l1(drv, mon)
    drv.apply(110.0, {"action": "review", "trip_id": path.stem, "alert_id": 0, "value": "wrong"})
    feed(drv, 200.0, [f"L1:{other}"])  # after the press, inside the window: counts as fired
    assert of(path, "rl_update") == []
    feed(drv, 401.0)
    (up,) = of(path, "rl_update")
    assert up["reason"] == "review_wrong" and up["arms"][arm] == -1 and up["arms"][other] == -1
    assert sorted(up["arms"].values()) == [-1, -1, 1, 1]


def test_end_trip_applies_pending_reviews(env):
    mon, profiles, drv = env
    arm, _, path = start_trip_with_l1(drv, mon)
    drv.apply(110.0, {"action": "review", "trip_id": path.stem, "alert_id": 0, "value": "correct"})
    drv.end_trip()
    (up,) = of(path, "rl_update")
    assert up["arms"] == {arm: 1} and profiles.load("An")["bandit"]["updates"] == 1
    assert records(path)[-1]["type"] == "trip_end"


def test_post_trip_review_updates_once_and_a_changed_answer_replaces_it(env):
    mon, profiles, drv = env
    arm, _, path = start_trip_with_l1(drv, mon)
    drv.end_trip()
    before = B.Bandit.from_dict(None, rng=rng()).post
    review = {"action": "review", "trip_id": path.stem, "alert_id": 0, "value": "correct"}
    drv.apply(500.0, review)
    drv.apply(501.0, review)  # the same answer again changes nothing
    assert len(of(path, "rl_update")) == 1
    assert drv.bandit.post[arm] == [before[arm][0] + 1, before[arm][1]]
    drv.apply(502.0, {**review, "value": "wrong"})
    assert drv.bandit.post[arm] == [before[arm][0], before[arm][1] + 1]
    assert profiles.load("An")["bandit"]["arms"] == drv.bandit.post
    assert trips.get_trip(C.LOG_DIR, path.stem)["alerts"][0]["review"] == "wrong"


def test_review_of_another_drivers_trip_goes_to_that_driver(env):
    mon, profiles, drv = env
    arm, _, path = start_trip_with_l1(drv, mon)
    drv.apply(110.0, {"action": "review", "trip_id": path.stem, "alert_id": 0, "value": "correct"})  # pending
    drv.apply(120.0, {"action": "select_profile", "name": "Binh"})
    assert profiles.load("An")["bandit"]["updates"] == 1 and drv.bandit.updates == 0
    drv.apply(130.0, {"action": "review", "trip_id": path.stem, "alert_id": 0, "value": "wrong"})
    assert profiles.load("An")["bandit"]["arms"][arm][1] == B.Bandit(rng=rng()).post[arm][1] + 1
    assert drv.bandit.updates == 0 and profiles.load("Binh").get("bandit", {}).get("updates", 0) == 0


def test_profile_selection_loads_its_posterior(env):
    _, profiles, drv = env
    prof = profiles.load("Chi")
    prof["bandit"] = {"arms": {"A4": [50, 1]}, "updates": 7}
    profiles.save(prof)
    drv.apply(1.0, {"action": "select_profile", "name": "Chi"})
    s = drv.learning_status()
    assert s["updates"] == 7 and s["probs"]["A4"] > 0.9


def test_disabled_is_always_a2(env, monkeypatch):
    mon, profiles, drv = env
    monkeypatch.setattr(C, "RL_ENABLED", False)
    prof = profiles.load("An")
    prof["bandit"] = {"arms": {"A4": [500, 1]}, "updates": 7}
    profiles.save(prof)
    drv.apply(0.0, {"action": "select_profile", "name": "An"})
    mon.base = BASE  # selecting a profile asks for a new calibration
    for i in range(5):
        feed(drv, 10.0 * i, ["calibrated"])
        mon.rules.micro.level = 2
        feed(drv, 10.0 * i + 1, ["L2"])
        mon.rules.micro.level = 0
        path = drv.log.path
        assert mon.rules.drowsy.active == "A2" and records(path)[0]["active_arm"] == "A2"
        assert drv.learning_status()["probs"]["A2"] == 1.0
        drv.end_trip()
        assert of(path, "rl_choice") == [] and of(path, "rl_update") == []
    assert profiles.load("An")["bandit"]["updates"] == 7


def test_status_carries_the_learning_object():
    shared = Shared()
    o = FrameOut(t=1.0, state="MONITORING", face=True, command=Command("ok", "green"))
    learning = {"arm": "A3", "probs": {"A3": 1.0}, "updates": 2}
    shared.publish(o, fps=12, ms=1, muted=False, profile="An", calib_progress=1.0, learning=learning)
    assert shared.snapshot()["learning"] == learning


# --- safety: L2/L3 do not depend on the arm or on learning -----------------------------------------------------------
@pytest.mark.parametrize("arm", list(DEFAULT_ARMS))
def test_l2_l3_timing_is_the_same_with_every_arm(env, arm):
    _, _, drv = env
    r = Rules(active_arm=arm)
    r.sm.go(0, State.SELF_TEST)
    r.sm.self_test_done(0, True)
    r.sm.calibration_done(0)
    r.set_baseline(BASE)
    drv.mon.rules, drv.mon.sm = r, r.sm
    closed = BASE.copy()
    closed[[0, 1]], closed[[8, 9]] = 0.7, 0.10
    at = {}
    for i in range(C.FPS * 4):
        o = r.step(i / C.FPS, closed, ema=0.0)
        if i == 0:
            o.onsets.insert(0, "calibrated")  # a trip with RL on: arm sampled, closures rewarded
        drv.note_frame(o, 1.0)
        r.drowsy.active = arm
        for e in o.onsets:
            at.setdefault(e, (i + 1) / C.FPS)
    assert (at["L2"], at["L3"]) == (2.0, 3.0)
    assert drv.bandit.updates == 1 and r.arbiter.step(4.0, r.sm.state, l2l3_level=3).mutable is False
