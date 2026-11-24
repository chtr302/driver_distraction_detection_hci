"""Dashboard server (Flask): one page, live status over Server-Sent Events, driver buttons as POST actions.

    GET  /                    dashboard (no external files: the Pi is offline)
    GET  /ui.css              UI kit shared with the data collector
    GET  /api/status          snapshot (+ last 60 s of score history and recent events)
    GET  /api/stream          SSE, one snapshot per processed frame (at most ~4 per second per client)
    GET  /api/profiles        driver profiles
    POST /api/action          {"action": mute|unmute|acknowledge|recalibrate|feedback|select_profile, ...}
Reachable only on the Pi's own password-protected access point (hardware.md); there is no login.
No camera image is served.
"""
from __future__ import annotations

import json
import threading
import time
from pathlib import Path

from flask import Flask, Response, jsonify, request

from wakeguard.web.state import Profiles, Shared

PAGE = Path(__file__).with_name("dashboard.html")
UI_CSS = Path(__file__).with_name("static") / "ui.css"  # UI kit shared with the data collector (lab/collect)


def create_app(shared: Shared, profiles: Profiles) -> Flask:
    app = Flask(__name__)

    @app.get("/")
    def index():
        return Response(PAGE.read_text(encoding="utf-8"), mimetype="text/html")

    @app.get("/ui.css")
    def ui_css():
        return Response(UI_CSS.read_text(encoding="utf-8"), mimetype="text/css")

    @app.get("/api/status")
    def status():
        return jsonify(shared.snapshot(with_history=True))

    @app.get("/api/profiles")
    def get_profiles():
        return jsonify({"profiles": profiles.list(), "active": shared.snapshot().get("profile")})

    @app.post("/api/action")
    def action():
        body = request.get_json(silent=True) or {}
        name = body.pop("action", None)
        try:
            shared.post(str(name), **body)
        except (ValueError, TypeError) as e:
            return jsonify({"ok": False, "error": str(e)}), 400
        return jsonify({"ok": True})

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
                yield f"data: {json.dumps(snap, ensure_ascii=False)}\n\n"
        return Response(gen(), mimetype="text/event-stream",
                        headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"})

    return app


def serve(shared: Shared, profiles: Profiles, host: str = "0.0.0.0", port: int = 5051) -> threading.Thread:
    app = create_app(shared, profiles)
    th = threading.Thread(target=lambda: app.run(host=host, port=port, threaded=True, use_reloader=False),
                          daemon=True, name="web")
    th.start()
    return th
