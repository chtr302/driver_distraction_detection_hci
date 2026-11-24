"""Dashboard API with Flask's test client; actions go through the queue, never straight into the engine."""
from __future__ import annotations

import json

import pytest

from wakeguard.monitor import FrameOut
from wakeguard.rules.arbiter import Command
from wakeguard.web.server import create_app
from wakeguard.web.state import Profiles, Shared


@pytest.fixture()
def env(tmp_path):
    shared, profiles = Shared(), Profiles(tmp_path / "profiles")
    return shared, profiles, create_app(shared, profiles).test_client()


def frame(t, kind="ok"):
    return FrameOut(t=t, state="MONITORING", face=True, ema=0.5, l1_share=0.1, l1_threshold=0.3,
                    command=Command(kind, "green", message="m"), onsets=["L1:A2"] if kind == "drowsy" else [])


def test_page_is_self_contained(env):
    _, _, c = env
    html = c.get("/").get_data(as_text=True)
    assert "<title>WakeGuard" in html and "http://" not in html and "https://" not in html
    css = c.get("/ui.css")
    assert css.status_code == 200 and "--accent" in css.get_data(as_text=True)


def test_status_reflects_published_frame(env):
    shared, _, c = env
    shared.publish(frame(1.0, "drowsy"), fps=12, ms=9, muted=False, profile="An", calib_progress=1)
    s = c.get("/api/status").get_json()
    assert s["kind"] == "drowsy" and s["profile"] == "An" and s["events"][0]["event"] == "L1:A2"
    assert s["history"][0][1] == 0.5


def test_actions_are_queued_and_validated(env):
    shared, _, c = env
    assert c.post("/api/action", json={"action": "mute"}).get_json()["ok"]
    assert c.post("/api/action", json={"action": "feedback", "value": "false_alarm"}).get_json()["ok"]
    assert c.post("/api/action", json={"action": "feedback", "value": "maybe"}).status_code == 400
    assert c.post("/api/action", json={"action": "shutdown"}).status_code == 400
    assert c.post("/api/action", json={"action": "select_profile", "name": "../etc"}).status_code == 400
    acts = shared.take_actions()
    assert [a["action"] for a in acts] == ["mute", "feedback"] and shared.take_actions() == []


def test_profiles_roundtrip(env):
    _, profiles, c = env
    p = profiles.load("Bình")
    profiles.save(p)
    assert c.get("/api/profiles").get_json()["profiles"] == ["Bình"]


def test_stream_sends_snapshots(env):
    shared, _, c = env
    shared.publish(frame(2.0), fps=12, ms=9, muted=True, profile="An", calib_progress=1)
    r = c.get("/api/stream", buffered=False)
    chunk = next(r.response).decode()
    r.close()
    assert chunk.startswith("data: ") and json.loads(chunk[6:])["muted"] is True
