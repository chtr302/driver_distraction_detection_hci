"""Fixes from the code review of 2026-12-05: inputs from a phone or a damaged file must never stop the monitor."""
import json

import pytest

from wakeguard.web.state import Profiles, Shared


@pytest.mark.parametrize("action,info", [
    ("mute", {"profile": "x"}),                      # crashed the camera loop before the fix
    ("feedback", {"value": "useful", "arm": "A1"}),
    ("select_profile", {"name": "An", "profile": "x"}),
    ("review", {"trip_id": "t", "alert_id": 0, "value": "correct", "x": 1}),
])
def test_extra_fields_are_refused(action, info):
    with pytest.raises(ValueError):
        Shared().post(action, **info)


@pytest.mark.parametrize("action,info", [
    ("mute", {}), ("end_trip", {}), ("feedback", {"value": "false_alarm"}), ("select_profile", {"name": "An"}),
    ("review", {"trip_id": "t", "alert_id": 0, "value": "wrong"}),
])
def test_valid_actions_still_queue(action, info):
    sh = Shared()
    sh.post(action, **info)
    assert sh.take_actions() == [{"action": action, **info}]


def test_api_refuses_extra_field(tmp_path):
    from wakeguard.web.server import create_app
    sh = Shared()
    client = create_app(sh, Profiles(tmp_path)).test_client()
    r = client.post("/api/action", json={"action": "mute", "profile": "x"})
    assert r.status_code == 400 and sh.take_actions() == []


def test_damaged_profile_is_moved_aside(tmp_path):
    pr = Profiles(tmp_path)
    (tmp_path / "An.json").write_text('{"name": "An", "bandit": {', encoding="utf-8")  # cut by a power loss
    prof = pr.load("An")
    assert prof["name"] == "An" and "bandit" not in prof
    assert not (tmp_path / "An.json").exists()
    assert len(list(tmp_path.glob("An.json.corrupt-*"))) == 1
    assert pr.list() == []


def test_profile_of_another_name_is_not_trusted(tmp_path):
    pr = Profiles(tmp_path)
    (tmp_path / "An.json").write_text(json.dumps({"name": "Binh"}), encoding="utf-8")
    assert pr.load("An")["name"] == "An"


def test_save_is_atomic_and_leaves_no_temp(tmp_path):
    pr = Profiles(tmp_path)
    pr.save({"name": "An", "trips": 3})
    assert pr.load("An")["trips"] == 3
    assert [p.name for p in tmp_path.iterdir()] == ["An.json"]
