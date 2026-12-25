"""Product app (docs/SPEC.md U2/U3): served by the Pi itself, with no external files."""
from __future__ import annotations

import pytest

from wakeguard.web import server
from wakeguard.web.state import Profiles, Shared


@pytest.fixture()
def env(tmp_path):
    shared, profiles = Shared(), Profiles(tmp_path / "profiles")
    return shared, profiles, server.create_app(shared, profiles, log_dir=tmp_path / "logs").test_client()


@pytest.mark.parametrize("url,mime,marker", [
    ("/", "text/html", "static/app.js"),
    ("/ui.css", "text/css", "--accent"),
    ("/static/app.js", "javascript", "api/stream"),
    ("/static/app.css", "text/css", ".nav"),
])
def test_files_are_served_without_external_urls(env, url, mime, marker):
    _, _, c = env
    r = c.get(url)
    text = r.get_data(as_text=True)
    r.close()
    assert r.status_code == 200 and mime in r.mimetype and marker in text
    assert "http://" not in text and "https://" not in text


def test_old_dashboard_is_gone(env):
    _, _, c = env
    assert not server.PAGE.with_name("dashboard.html").exists()
    assert c.get("/dashboard.html").status_code == 404


def test_mute_default_is_saved_applied_and_is_not_a_driver(env):
    shared, profiles, c = env
    assert c.get("/api/settings").get_json() == {"mute_default": False}
    assert c.post("/api/settings", json={"mute_default": True}).get_json()["ok"]
    assert c.get("/api/settings").get_json() == {"mute_default": True}
    assert [a["action"] for a in shared.take_actions()] == ["mute"]
    assert profiles.list() == []


@pytest.mark.parametrize("body", [{}, {"mute_default": "yes"}, [True]])
def test_bad_settings_are_rejected(env, body):
    shared, _, c = env
    assert c.post("/api/settings", json=body).status_code == 400
    assert shared.take_actions() == []


def test_saved_mute_default_is_queued_at_start(env, monkeypatch):
    shared, profiles, c = env
    c.post("/api/settings", json={"mute_default": True})
    shared.take_actions()
    monkeypatch.setattr("flask.Flask.run", lambda *a, **k: None)
    server.serve(shared, profiles).join(2)
    assert [a["action"] for a in shared.take_actions()] == ["mute"]


def test_status_threshold_follows_the_learning_arm(env):
    shared, _, c = env
    with shared._lock:
        shared._snap = {"seq": 1, "delta": 2.0}
    assert c.get("/api/status").get_json()["delta"] == 2.0
    with shared._lock:
        shared._snap = {"seq": 2, "delta": 2.0, "learning": {"arm": "A3", "updates": 1}}
    assert c.get("/api/status").get_json()["delta"] == 3.0
