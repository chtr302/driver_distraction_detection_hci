"""Product app server (Flask): one page, live status over Server-Sent Events, driver buttons as POST actions.

    GET  /                    product app (app.html; no external files: the Pi is offline)
    GET  /static/app.js|css   app code and page layout
    GET  /ui.css              UI kit shared with the data collector
    GET  /api/status          snapshot (+ last 60 s of score history and recent events)
    GET  /api/stream          SSE, one snapshot per processed frame (at most ~4 per second per client)
    GET  /api/profiles        driver profiles
    GET  /api/trips           {"trips": [trip_id, start, duration_s, driver, counts {L1,L2,L3,yawn,distraction}, open]},
                              newest first
    GET  /api/trips/<id>      the same plus alerts [alert_id, wall, level, detail, review]
    GET  /api/device          {"items": [id camera|outputs|ir_lamps|power, status ok|warn|fail|unknown, detail]}
    GET  /api/preview.jpg     camera preview (320x240 JPEG, face box and eye points), 204 until one is ready;
                              asking for it is what makes the camera loop produce it (web/preview.py)
    GET  /api/preview.mjpg    the same as a stream (multipart MJPEG): each new preview as it is made, for
                              PREVIEW_STREAM_S at most (the page reopens it), so a forgotten tab cannot keep it alive
    POST /api/action          {"action": mute|unmute|acknowledge|recalibrate|feedback|select_profile|end_trip|set_rules,
                              ...}; set_rules {distraction_alert: bool,
                              distraction_s: 2|3|4|5, yawn_count: 2|3|4|5} for the current driver
    POST /api/trip/end        end the running trip
    POST /api/trips/<id>/alerts/<n>/review   {"value": correct|wrong}
    GET/POST /api/settings    {"mute_default": bool}: start muted (L1 beeps only) after the next boot; POST also
                              applies it now
POSTs only queue: the camera loop applies them and is the only writer of the trip logs.
Reachable only on the Pi's own password-protected access point (hardware.md); there is no login.
The camera image is served only as that preview: in memory, never stored, made only while asked for.
"""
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
PREVIEW_STREAM_S = 120.0  # one preview stream lasts this long; the page opens a new one while the box is visible
UI_CSS = Path(__file__).with_name("static") / "ui.css"  # UI kit shared with the data collector (lab/collect)


def settings_path(profiles: Profiles) -> Path:
    return profiles.folder / "app.settings"  # not *.json: Profiles.list() must not take it for a driver


def mute_default(profiles: Profiles) -> bool:
    try:
        return json.loads(settings_path(profiles).read_text(encoding="utf-8"))["mute_default"] is True
    except (OSError, ValueError, KeyError, TypeError):  # missing or damaged: sound on
        return False


def with_arm_delta(snap: dict) -> dict:
    """The L1 threshold depends on the arm in use (learning layer); the score chart must draw that one."""
    arm = (snap.get("learning") or {}).get("arm")
    return {**snap, "delta": DEFAULT_ARMS[arm].delta} if arm in DEFAULT_ARMS else snap


def create_app(shared: Shared, profiles: Profiles, log_dir: Path | None = None) -> Flask:
    app = Flask(__name__)
    log_dir = Path(log_dir or C.LOG_DIR)

    def live(trip: dict) -> dict:
        """The running trip's file only grows on changes; take its duration from the camera loop."""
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
        body = request.get_json(silent=True) or {}
        name = body.pop("action", None)
        return queue(str(name), **body)

    @app.get("/api/trips")
    def get_trips():
        return jsonify({"trips": [live(t) for t in trips.list_trips(log_dir)]})

    @app.get("/api/trips/<trip_id>")
    def get_trip(trip_id):
        trip = trips.get_trip(log_dir, trip_id)
        return not_found() if trip is None else jsonify(live(trip))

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
                if time.monotonic() - last < 0.25:  # limit to ~4 updates/s per client
                    time.sleep(0.25 - (time.monotonic() - last))
                    snap = shared.snapshot()
                seq, last = snap.get("seq", 0), time.monotonic()
                yield f"data: {json.dumps(with_arm_delta(snap), ensure_ascii=False)}\n\n"
        return Response(gen(), mimetype="text/event-stream",
                        headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"})

    return app


def serve(shared: Shared, profiles: Profiles, host: str = "0.0.0.0", port: int = 5051) -> threading.Thread:
    app = create_app(shared, profiles)
    if mute_default(profiles):
        shared.post("mute")  # applied by the camera loop on its first frame
    th = threading.Thread(target=lambda: app.run(host=host, port=port, threaded=True, use_reloader=False),
                          daemon=True, name="web")
    th.start()
    return th
