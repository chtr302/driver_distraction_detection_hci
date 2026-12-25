"""Pictures of an alert: there for the answer, gone after it, never on disk."""
from __future__ import annotations

import cv2
import numpy as np
import pytest

from test_trip_start import CLOSED, OPEN, Sim
from wakeguard import config as C
from wakeguard.events.photos import MAX_ALERTS, SIZE, Photos, face_picture
from wakeguard.web import server
from wakeguard.web.state import Profiles, Shared


def frame(v=100):
    return np.full((480, 640, 3), v, np.uint8)


def shade(jpeg):
    return int(cv2.imdecode(np.frombuffer(jpeg, np.uint8), cv2.IMREAD_GRAYSCALE).mean())


@pytest.fixture()
def env(tmp_path, monkeypatch):
    sim, shared = Sim(tmp_path, monkeypatch), Shared()
    sim.drv.photos = shared.photos
    web = server.create_app(shared, Profiles(tmp_path / "p"), log_dir=C.LOG_DIR).test_client()

    def play(seconds, raw):
        for _ in range(round(seconds * C.FPS)):
            sim.run(1 / C.FPS, raw)
            if sim.drv.log is not None:
                shared.photos.add(sim.t, frame(), None)
            sim.drv.note_frame(sim.out, 10.0)
    sim.do("start_trip")
    sim.calibrated()
    return sim, shared, web, play


def test_pictures_are_shown_until_the_answer(env, tmp_path):
    sim, shared, web, play = env
    play(5, OPEN)
    play(3.5, CLOSED)                                         # L2, then L3
    trip = sim.drv.log.path.stem
    alerts = web.get(f"/api/trips/{trip}").get_json()["alerts"]
    assert [(a["level"], a["photos"]) for a in alerts] == [("L2", 4), ("L3", 4)]
    url = f"/api/trips/{trip}/alerts/0/photos/3.jpg"
    r = web.get(url)
    assert r.status_code == 200 and r.mimetype == "image/jpeg" and r.headers["Cache-Control"] == "no-store"
    sim.do("review", trip_id=trip, alert_id=0, value="correct")
    assert web.get(url).status_code == 404
    alerts = web.get(f"/api/trips/{trip}").get_json()["alerts"]
    assert [(a["review"], a["photos"]) for a in alerts] == [("correct", 0), (None, 4)]
    assert not [p for p in tmp_path.rglob("*") if p.suffix not in ("", ".json", ".jsonl")]  # nothing on disk


@pytest.mark.parametrize("how", ["new trip", "other driver"])
def test_unanswered_pictures_do_not_reach_the_next_driver(env, how):
    sim, shared, _, play = env
    play(5, OPEN)
    play(3, CLOSED)
    trip = sim.drv.log.path.stem
    play(5, OPEN)
    sim.do("end_trip")
    assert shared.photos.count(trip, 0) == 4                  # can still be answered after the trip
    if how == "new trip":
        sim.do("start_trip")
        sim.calibrated()
    else:
        sim.do("select_profile", name="Binh")
    assert shared.photos.count(trip, 0) == 0


def test_l1_pictures_cover_the_last_90_s_and_l2_the_last_3():
    p = Photos()
    for i in range(1201):
        p.add(i / 10, frame(i // 10), None)                   # brightness = second
    p.keep("trip_a", 0, "L1", 120.0)
    p.keep("trip_a", 1, "L2", 120.0)
    p.keep("trip_a", 2, "yawn", 120.0)                        # no answer buttons, no pictures
    assert [shade(p.get("trip_a", 0, n)) for n in range(4)] == pytest.approx([30, 60, 90, 120], abs=2)
    assert [shade(p.get("trip_a", 1, n)) for n in range(4)] == pytest.approx([117, 118, 119, 120], abs=2)
    assert p.count("trip_a", 2) == 0


def test_memory_is_bounded():
    p = Photos()
    for i in range(6000):
        p.add(i / 2, frame()[:48, :64], None)
    assert len(p._recent) <= 182
    for n in range(100):
        p.keep("trip_a", n, "L2", 3000.0)
    assert len(p._kept) == MAX_ALERTS and p.count("trip_a", 99) and not p.count("trip_a", 0)


def test_face_cut_out_survives_a_face_at_the_edge():
    for x in (0.5, 0.02, 1.3):
        lm = np.array([[x - 0.1, 0.4, 0], [x + 0.1, 0.7, 0]])
        img = cv2.imdecode(np.frombuffer(face_picture(frame(), lm), np.uint8), cv2.IMREAD_COLOR)
        assert max(img.shape[:2]) == SIZE
