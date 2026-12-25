"""Web server (Flask) for the driver's phone: pages, live status and buttons.

GET   /  /api/status  /api/stream  /api/profiles  /api/trips  /api/trips/<id>  /api/trips/<id>/alerts/<n>/photos/<k>.jpg
      /api/device  /api/settings
      /api/preview.jpg  /api/preview.mjpg
POST  /api/action  /api/trip/end  /api/trips/<id>/alerts/<n>/review  /api/settings
A POST only queues the action; the camera loop carries it out. No login: the Pi's own Wi-Fi is the protection."""
from __future__ import annotations

import json
import threading
import time
from pathlib import Path

from flask import Flask, Response, jsonify, request

from wakeguard import config as C
from wakeguard.events import trips
from wakeguard.rules.drowsiness import DEFAULT_ARMS
from wakeguard.web.state import Profiles, Shared

PAGE = Path(__file__).with_name("app.html")
PREVIEW_STREAM_S = 120.0  # seconds; the page then reconnects
UI_CSS = Path(__file__).with_name("static") / "ui.css"


def settings_path(profiles: Profiles) -> Path:
    """File of the app settings (not *.json, or it would look like a driver)."""
    return profiles.folder / "app.settings"


def mute_default(profiles: Profiles) -> bool:
    """Start muted? False if the file is missing or damaged."""
    try:
        return json.loads(settings_path(profiles).read_text(encoding="utf-8"))["mute_default"] is True
    except (OSError, ValueError, KeyError, TypeError):
        return False


def with_arm_delta(snap: dict) -> dict:
    """Adds the active arm's score limit, for the chart."""
    arm = (snap.get("learning") or {}).get("arm")
    return {**snap, "delta": DEFAULT_ARMS[arm].delta} if arm in DEFAULT_ARMS else snap


def create_app(shared: Shared, profiles: Profiles, log_dir: Path | None = None) -> Flask:
    """Builds the Flask app with all routes."""
    app = Flask(__name__)
    log_dir = Path(log_dir or C.LOG_DIR)

    def live(trip: dict) -> dict:
        """Takes the running trip's duration from the camera loop."""
        snap = shared.snapshot()
        if trip["open"] and snap.get("trip_id") == trip["trip_id"]:
            trip["duration_s"] = snap["trip_elapsed_s"]
        return trip

    def queue(action: str, **info):
        try:
            shared.post(action, **info)
        except (ValueError, TypeError) as e:
            return jsonify({"ok": False, "error": str(e)}), 400
        return jsonify({"ok": True})

    def not_found():
        return jsonify({"ok": False, "error": "no such trip or alert"}), 404

    @app.get("/")
    def index():
        return Response(PAGE.read_text(encoding="utf-8"), mimetype="text/html")

    @app.get("/ui.css")
    def ui_css():
        return Response(UI_CSS.read_text(encoding="utf-8"), mimetype="text/css")

    @app.get("/api/status")
    def status():
        return jsonify(with_arm_delta(shared.snapshot(with_history=True)))

    @app.get("/api/settings")
    def get_settings():
        return jsonify({"mute_default": mute_default(profiles)})

    @app.post("/api/settings")
    def set_settings():
        body = request.get_json(silent=True)
        value = body.get("mute_default") if isinstance(body, dict) else None
        if not isinstance(value, bool):
            return jsonify({"ok": False, "error": "mute_default must be true or false"}), 400
        settings_path(profiles).write_text(json.dumps({"mute_default": value}), encoding="utf-8")
        return queue("mute" if value else "unmute")

    @app.get("/api/profiles")
    def get_profiles():
        return jsonify({"profiles": profiles.list(), "active": shared.snapshot().get("profile")})

    @app.post("/api/action")
    def action():
        body = request.get_json(silent=True)
        if not isinstance(body, dict):
            return jsonify({"ok": False, "error": "a JSON object is needed"}), 400
        name = body.pop("action", None)
        if name == "select_profile" and isinstance(body.get("name"), str):
            other = profiles.clash(body["name"])
            if other:
                return jsonify({"ok": False, "error": f"tên này trùng với hồ sơ “{other}”, hãy chọn tên khác"}), 400
        return queue(str(name), **body)

    @app.get("/api/trips")
    def get_trips():
        return jsonify({"trips": [live(t) for t in trips.list_trips(log_dir)]})

    @app.get("/api/trips/<trip_id>")
    def get_trip(trip_id):
        trip = trips.get_trip(log_dir, trip_id)
        if trip is None:
            return not_found()
        for a in trip["alerts"]:
            a["photos"] = shared.photos.count(trip_id, a["alert_id"])
        return jsonify(live(trip))

    @app.get("/api/trips/<trip_id>/alerts/<int:alert_id>/photos/<int:n>.jpg")
    def alert_photo(trip_id, alert_id, n):
        jpeg = shared.photos.get(trip_id, alert_id, n)
        if jpeg is None:
            return Response(status=404)
        return Response(jpeg, mimetype="image/jpeg", headers={"Cache-Control": "no-store"})

    @app.post("/api/trips/<trip_id>/alerts/<int:alert_id>/review")
    def review(trip_id, alert_id):
        trip = trips.get_trip(log_dir, trip_id)
        if trip is None or alert_id >= len(trip["alerts"]):
            return not_found()
        body = request.get_json(silent=True)
        value = body.get("value") if isinstance(body, dict) else None
        return queue("review", trip_id=trip_id, alert_id=alert_id, value=str(value))

    @app.post("/api/trip/end")
    def end_trip():
        return queue("end_trip")

    @app.get("/api/device")
    def device():
        return jsonify({"items": shared.device()})

    @app.get("/api/preview.jpg")
    def preview():
        jpeg = shared.want_preview()
        if jpeg is None:
            return Response(status=204, headers={"Cache-Control": "no-store"})
        return Response(jpeg, mimetype="image/jpeg", headers={"Cache-Control": "no-store"})

    @app.get("/api/preview.mjpg")
    def preview_stream():
        def gen():
            last, end = None, time.monotonic() + PREVIEW_STREAM_S
            while time.monotonic() < end:
                jpeg = shared.want_preview()
                if jpeg is not None and jpeg is not last:
                    last = jpeg
                    yield (b"--frame\r\nContent-Type: image/jpeg\r\nContent-Length: " + str(len(jpeg)).encode()
                           + b"\r\n\r\n" + jpeg + b"\r\n")
                time.sleep(0.03)
        return Response(gen(), mimetype="multipart/x-mixed-replace; boundary=frame",
                        headers={"Cache-Control": "no-store", "X-Accel-Buffering": "no"})

    @app.get("/api/stream")
    def stream():
        def gen():
            seq = -1
            last = 0.0
            while True:
                snap = shared.wait(seq, timeout=2.0)
                if snap.get("seq", 0) == seq:
                    yield ": keep-alive\n\n"
                    continue
                if time.monotonic() - last < 0.25:  # at most 4 per second
                    time.sleep(0.25 - (time.monotonic() - last))
                    snap = shared.snapshot()
                seq, last = snap.get("seq", 0), time.monotonic()
                yield f"data: {json.dumps(with_arm_delta(snap), ensure_ascii=False)}\n\n"
        return Response(gen(), mimetype="text/event-stream",
                        headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"})

    return app


def serve(shared: Shared, profiles: Profiles, host: str = "0.0.0.0", port: int = 5051) -> threading.Thread:
    """Runs the server on its own thread."""
    app = create_app(shared, profiles)
    if mute_default(profiles):
        shared.post("mute")
    th = threading.Thread(target=lambda: app.run(host=host, port=port, threaded=True, use_reloader=False),
                          daemon=True, name="web")
    th.start()
    return th
