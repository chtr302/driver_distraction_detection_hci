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


def test_name_clash_leaves_the_other_profile_untouched(tmp_path):
    # "An Nguyen" and "An_Nguyen" share An_Nguyen.json; the first fix moved it aside and lost the RL posterior
    from wakeguard.web.state import ProfileClash
    pr = Profiles(tmp_path)
    pr.save({"name": "An Nguyen", "trips": 7, "bandit": {"arms": {}}})
    with pytest.raises(ProfileClash):
        pr.load("An_Nguyen")
    assert pr.load("An Nguyen")["trips"] == 7 and pr.list() == ["An Nguyen"]


def test_two_damaged_files_in_one_second_both_kept(tmp_path):
    pr = Profiles(tmp_path)
    for _ in range(2):
        (tmp_path / "An.json").write_text("{", encoding="utf-8")
        pr.load("An")
    assert len(list(tmp_path.glob("An.json.corrupt-*"))) == 2


def test_damaged_file_that_cannot_be_moved_still_gives_a_profile(tmp_path, monkeypatch):
    from pathlib import Path
    pr = Profiles(tmp_path)
    (tmp_path / "An.json").write_text("{", encoding="utf-8")
    monkeypatch.setattr(Path, "rename", lambda self, target: (_ for _ in ()).throw(OSError("read-only")))
    assert pr.load("An")["name"] == "An"


def test_list_skips_files_that_are_not_profiles(tmp_path):
    pr = Profiles(tmp_path)
    (tmp_path / "a.json").write_text("[]", encoding="utf-8")
    (tmp_path / "b.json").write_text('{"x": 1}', encoding="utf-8")
    pr.save({"name": "An"})
    assert pr.list() == ["An"]


@pytest.mark.parametrize("name", [True, 123, None, ["An"]])
def test_profile_name_must_be_text(name):
    with pytest.raises(ValueError):
        Shared().post("select_profile", name=name)


def test_close_releases_pins_even_if_silencing_fails():
    from wakeguard.io.hal import Annunciator, MockDriver

    class Broken(MockDriver):
        closed = False

        def set_buzzer(self, t, on):
            raise RuntimeError("gpio gone")

        def close(self):
            Broken.closed = True

    a = Annunciator(Broken())
    with pytest.raises(RuntimeError):
        a.close()
    assert Broken.closed


def test_save_is_atomic_and_leaves_no_temp(tmp_path):
    pr = Profiles(tmp_path)
    pr.save({"name": "An", "trips": 3})
    assert pr.load("An")["trips"] == 3
    assert [p.name for p in tmp_path.iterdir()] == ["An.json"]
