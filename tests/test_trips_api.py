"""Acceptance tests for task U1 (docs/SPEC.md "U1. Backend: trips, reviews, device check").

Written by the reviewer before the task; read-only for the coding session. The whole file is skipped until
`wakeguard/events/trips.py` exists.

Contract fixed here:
- `EventLog(path, *, source=..., active_arm=..., driver=...)`; `trip_start` carries `trip_id` (= the file stem, e.g.
  "trip_20261204_101500") and `driver`.
- `wakeguard.events.trips.append_review(log_dir, trip_id, alert_id, value)` is what the camera loop calls (single
  writer); it appends `{"type": "review", "alert_id", "value", "wall"}` to that trip's file.
- `create_app(shared, profiles, log_dir=...)`.
- Alerts of a trip: onsets `L1:<active arm>`, `L2`, `L3` in time order, `alert_id` = index; other arms and
  `distraction` are not alerts. A later review of the same alert wins.
- `Shared.publish(..., trip={"trip_id", "elapsed_s", "counts"})` puts `trip_id`, `trip_elapsed_s`, `trip_counts`
  into `/api/status`.
"""
from __future__ import annotations

import json

import pytest

pytest.importorskip("wakeguard.events.trips")

from wakeguard.events import trips  # noqa: E402
from wakeguard.events.log import EventLog  # noqa: E402
from wakeguard.monitor import FrameOut  # noqa: E402
from wakeguard.rules.arbiter import Command  # noqa: E402
from wakeguard.web.server import create_app  # noqa: E402
from wakeguard.web.state import Profiles, Shared  # noqa: E402


def make_trip(log_dir, stem, driver, onsets_at, closed=True, arm="A2"):
    """onsets_at: {t: [onset, ...]}; frames every 0.5 s up to the last onset + 1 s."""
    log = EventLog(log_dir / f"{stem}.jsonl", source="test", active_arm=arm, driver=driver)
    last = max(onsets_at) + 1.0 if onsets_at else 1.0
    t = 0.0
    while t <= last:
        ons = onsets_at.get(round(t, 1), [])
        kind = "microsleep" if "L2" in ons else ("drowsy" if any(o.startswith("L1") for o in ons) else "ok")
        log.frame(FrameOut(t=t, state="MONITORING", face=True, onsets=list(ons), command=Command(kind, "green")), 1.0)
        t = round(t + 0.5, 1)
    if closed:
        log.close()
    return log


@pytest.fixture()
def env(tmp_path):
    logs = tmp_path / "logs"
    logs.mkdir()
    shared, profiles = Shared(), Profiles(tmp_path / "profiles")
    app = create_app(shared, profiles, log_dir=logs)
    return logs, shared, app.test_client()


def test_trip_start_has_id_and_driver(env):
    logs, _, _ = env
    make_trip(logs, "trip_20261201_080000", "An", {})
    first = json.loads((logs / "trip_20261201_080000.jsonl").read_text(encoding="utf-8").splitlines()[0])
    assert first["type"] == "trip_start" and first["trip_id"] == "trip_20261201_080000" and first["driver"] == "An"


def test_list_newest_first_with_counts(env):
    logs, _, c = env
    make_trip(logs, "trip_20261201_080000", "An", {2.0: ["L1:A2"], 3.0: ["L1:A1"], 5.0: ["L2"], 6.0: ["distraction"]})
    make_trip(logs, "trip_20261202_090000", "Binh", {1.0: ["L2", "L3"]}, closed=False)
    r = c.get("/api/trips")
    assert r.status_code == 200
    items = r.get_json()["trips"]
    assert [t["trip_id"] for t in items] == ["trip_20261202_090000", "trip_20261201_080000"]
    old = items[1]
    # L1:A1 is not the active arm; "distraction" alone is only logged ("distraction_alert" reached the driver)
    want = {"L1": 1, "L2": 1, "L3": 0, "yawn": 0, "distraction": 0}
    assert old["driver"] == "An" and old["counts"] == want
    assert old["open"] is False and old["duration_s"] > 0
    assert items[0]["open"] is True and items[0]["counts"] == {"L1": 0, "L2": 1, "L3": 1, "yawn": 0, "distraction": 0}


def test_detail_lists_alerts_in_order(env):
    logs, _, c = env
    make_trip(logs, "trip_20261201_080000", "An", {2.0: ["L1:A2"], 5.0: ["L2"], 7.0: ["L3", "unresponsive"]})
    d = c.get("/api/trips/trip_20261201_080000").get_json()
    assert [(a["alert_id"], a["level"]) for a in d["alerts"]] == [(0, "L1"), (1, "L2"), (2, "L3")]
    assert all(a["review"] is None for a in d["alerts"]) and all(a.get("wall") for a in d["alerts"])


def test_review_is_queued_not_written_by_web(env):
    logs, shared, c = env
    make_trip(logs, "trip_20261201_080000", "An", {2.0: ["L1:A2"]})
    before = (logs / "trip_20261201_080000.jsonl").read_text(encoding="utf-8")
    r = c.post("/api/trips/trip_20261201_080000/alerts/0/review", json={"value": "wrong"})
    assert r.status_code == 200 and r.get_json()["ok"]
    assert (logs / "trip_20261201_080000.jsonl").read_text(encoding="utf-8") == before  # web thread wrote nothing
    acts = shared.take_actions()
    assert acts and acts[0]["action"] == "review" and acts[0]["trip_id"] == "trip_20261201_080000"
    assert acts[0]["alert_id"] == 0 and acts[0]["value"] == "wrong"


def test_review_append_and_latest_wins(env):
    logs, _, c = env
    make_trip(logs, "trip_20261201_080000", "An", {2.0: ["L1:A2"], 4.0: ["L2"]})
    trips.append_review(logs, "trip_20261201_080000", 1, "correct")
    trips.append_review(logs, "trip_20261201_080000", 0, "wrong")
    trips.append_review(logs, "trip_20261201_080000", 0, "correct")
    d = c.get("/api/trips/trip_20261201_080000").get_json()
    assert [a["review"] for a in d["alerts"]] == ["correct", "correct"]
    last = json.loads((logs / "trip_20261201_080000.jsonl").read_text(encoding="utf-8").splitlines()[-1])
    assert last["type"] == "review" and last["alert_id"] == 0 and last["value"] == "correct" and last.get("wall")


@pytest.mark.parametrize("url,body,code", [
    ("/api/trips/trip_20261201_080000/alerts/0/review", {"value": "maybe"}, 400),
    ("/api/trips/trip_20261201_080000/alerts/9/review", {"value": "wrong"}, 404),
    ("/api/trips/no_such_trip/alerts/0/review", {"value": "wrong"}, 404),
    ("/api/trips/..%2Fsecrets/alerts/0/review", {"value": "wrong"}, 404),
])
def test_review_rejects_bad_requests(env, url, body, code):
    logs, shared, c = env
    make_trip(logs, "trip_20261201_080000", "An", {2.0: ["L1:A2"]})
    assert c.post(url, json=body).status_code == code
    assert shared.take_actions() == []


def test_unknown_trip_is_404(env):
    _, _, c = env
    assert c.get("/api/trips/no_such_trip").status_code == 404


def test_end_trip_is_queued(env):
    _, shared, c = env
    assert c.post("/api/trip/end").get_json()["ok"]
    assert [a["action"] for a in shared.take_actions()] == ["end_trip"]


def test_device_check_reports_unknown_instead_of_guessing(env):
    _, _, c = env
    items = c.get("/api/device").get_json()["items"]
    by = {i["id"]: i for i in items}
    assert set(by) >= {"camera", "outputs", "ir_lamps", "power"}
    assert all(i["status"] in {"ok", "warn", "fail", "unknown"} and i.get("detail") for i in items)
    assert by["ir_lamps"]["status"] == "unknown"  # no ESP32 link yet (T6): never report a guessed "ok"


def test_status_carries_trip(env):
    _, shared, c = env
    out = FrameOut(t=12.0, state="MONITORING", face=True, ema=0.1, l1_share=0.0, l1_threshold=0.3,
                   command=Command("ok", "green"))
    shared.publish(out, fps=12, ms=60, muted=False, profile="An", calib_progress=1.0,
                   trip={"trip_id": "trip_20261204_101500", "elapsed_s": 12.0, "counts": {"L1": 1, "L2": 0, "L3": 0}})
    s = c.get("/api/status").get_json()
    assert s["trip_id"] == "trip_20261204_101500" and s["trip_elapsed_s"] == 12.0
    assert s["trip_counts"] == {"L1": 1, "L2": 0, "L3": 0}
