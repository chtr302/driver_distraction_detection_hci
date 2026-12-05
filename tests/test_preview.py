"""Camera preview: made only while asked for, never served stale, never cached; the picture is a real JPEG."""
import numpy as np
import pytest

from wakeguard.web import preview
from wakeguard.web.server import create_app
from wakeguard.web.state import Profiles, Shared


@pytest.fixture
def env(tmp_path):
    shared = Shared()
    client = create_app(shared, Profiles(tmp_path / "profiles"), log_dir=tmp_path / "logs").test_client()
    return shared, client


def test_not_made_until_a_phone_asks(env):
    shared, client = env
    assert not shared.preview_wanted()
    r = client.get("/api/preview.jpg")
    assert r.status_code == 204 and r.headers["Cache-Control"] == "no-store"
    assert shared.preview_wanted()


def test_served_when_fresh_then_dropped_when_stale(env, monkeypatch):
    shared, client = env
    client.get("/api/preview.jpg")
    shared.set_preview(b"\xff\xd8fake\xff\xd9")
    r = client.get("/api/preview.jpg")
    assert r.status_code == 200 and r.mimetype == "image/jpeg" and r.data.startswith(b"\xff\xd8")
    assert r.headers["Cache-Control"] == "no-store"
    monkeypatch.setattr(Shared, "PREVIEW_MAX_AGE_S", -1.0)  # the camera loop stopped: never show an old picture
    assert client.get("/api/preview.jpg").status_code == 204


def test_request_stops_mattering_after_hold(env, monkeypatch):
    shared, client = env
    client.get("/api/preview.jpg")
    monkeypatch.setattr(Shared, "PREVIEW_HOLD_S", -1.0)
    assert not shared.preview_wanted()


@pytest.mark.parametrize("with_face", [False, True])
def test_render_is_a_small_jpeg(with_face):
    rgb = np.full((480, 640, 3), 128, np.uint8)
    lm = None
    if with_face:
        lm = np.zeros((478, 3), np.float32)
        lm[:, 0] = np.linspace(0.3, 0.7, 478)
        lm[:, 1] = np.linspace(0.2, 0.8, 478)
    jpg = preview.render(rgb, lm)
    assert jpg[:2] == b"\xff\xd8" and jpg[-2:] == b"\xff\xd9"
    import cv2
    img = cv2.imdecode(np.frombuffer(jpg, np.uint8), cv2.IMREAD_COLOR)
    assert img.shape == (240, 320, 3)


def test_stream_pushes_new_previews_and_ends(env, monkeypatch):
    from wakeguard.web import server
    shared, client = env
    monkeypatch.setattr(server, "PREVIEW_STREAM_S", 0.3)  # a stream must end on its own (a forgotten tab)
    shared.want_preview()
    shared.set_preview(b"\xff\xd8one\xff\xd9")
    r = client.get("/api/preview.mjpg")
    assert r.mimetype == "multipart/x-mixed-replace" and r.headers["Cache-Control"] == "no-store"
    body = r.get_data()  # returns once the stream has ended
    assert body.count(b"--frame") == 1 and b"\xff\xd8one\xff\xd9" in body  # the same preview is not sent twice
    assert shared.preview_wanted()
