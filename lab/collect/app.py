"""Data collection web app (runs on the Pi, natively, in .venv312).

    python -m lab.collect.app --port 8000                     # Pi, rpicam backend
    python -m lab.collect.app --backend cv2 --no-beep         # laptop webcam, dev only
    python -m lab.collect.app --script-scale 0.1              # 10x shorter script for dry runs
"""
from __future__ import annotations

import argparse
import json
import logging
import re
import shutil
import subprocess
import tempfile
import threading
import zipfile
from pathlib import Path

from flask import Flask, Response, jsonify, request, send_file

from lab.collect.cue import Cue
from lab.collect.power import PowerMonitor, file_reader
from lab.collect.script import guide
from lab.collect.session import Collector
from lab.collect.writer import SubjectRegistry
from wakeguard.vision.capture import COLOR_MODES, open_source
from wakeguard.config import GPIO_BUZZER, PROJECT_ROOT
from wakeguard.vision.face_types import FACE_BACKENDS

PAGE = Path(__file__).with_name("templates") / "collect.html"
UI_CSS = Path(__file__).resolve().parents[2] / "wakeguard/web/static/ui.css"  # UI kit shared with the product
POWEROFF = ["/usr/bin/systemctl", "poweroff"]
SESSION_RE = re.compile(r"^S\d+_\d{8}-\d{6}$")
# Face video: only from the Pi's own password-protected AP (or this machine), never from a shared network
DOWNLOAD_NETS = ("10.42.0.", "127.0.0.1", "::1")

app = Flask(__name__)
collector: Collector | None = None
poweroff_mode = "dry"  # "real" only on the Pi: this must never power off a laptop


def _ok(fn, *args):
    try:
        fn(*args)
    except (RuntimeError, ValueError, FileExistsError, KeyError) as e:
        return jsonify({"error": str(e)}), 400
    return jsonify(collector.status())


@app.get("/")
def index():
    return send_file(PAGE)


@app.get("/ui.css")
def ui_css():
    return send_file(UI_CSS, mimetype="text/css")


@app.get("/api/status")
def status():
    return jsonify(collector.status())


@app.get("/api/guide")
def get_guide():
    return jsonify(guide(collector.script_scale))


def _session_files(session_id: str) -> dict[str, Path] | None:
    """Files of one finished session, or None; the id is validated because it comes from the URL."""
    if not SESSION_RE.match(session_id):
        return None
    if collector.writer is not None and collector.meta["session_id"] == session_id:
        return None
    folder = collector.sessions_dir / session_id.split("_")[0]
    candidates = {"meta": folder / f"{session_id}.meta.json", "video": folder / f"{session_id}.mp4",
                  "csv": folder / f"{session_id}.csv", "partial": folder / f"{session_id}.csv.partial"}
    found = {k: p for k, p in candidates.items() if p.exists()}
    return found if "meta" in found else None


@app.get("/api/sessions")
def sessions():
    rows = []
    for meta_path in sorted(collector.sessions_dir.glob("*/*.meta.json"), key=lambda p: p.stat().st_mtime, reverse=True):
        session_id = meta_path.name.removesuffix(".meta.json")
        files = _session_files(session_id)
        if files is None:
            continue
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
        rows.append({"session_id": session_id, "completed": meta.get("completed"), "start_time": meta.get("start_time"),
                     "has_video": "video" in files, "downloaded": files["meta"].with_suffix("").with_suffix(".downloaded").exists(), "mb": round(sum(p.stat().st_size for p in files.values()) / 1e6, 1)})
    return jsonify({"download_allowed": request.remote_addr.startswith(DOWNLOAD_NETS), "sessions": rows})


@app.get("/download/<session_id>/<kind>")
def download(session_id: str, kind: str):
    if not request.remote_addr.startswith(DOWNLOAD_NETS):
        return jsonify({"error": "Chỉ tải được khi nối vào Wi-Fi của Pi"}), 403
    files = _session_files(session_id)
    if files is None:
        return jsonify({"error": "Không có phiên này"}), 404
    if kind in files:
        return send_file(files[kind].resolve(), as_attachment=True, download_name=files[kind].name)
    if kind != "zip":
        return jsonify({"error": "Không có file này"}), 404
    marker = files["meta"].with_suffix("").with_suffix(".downloaded")
    tmp = Path(tempfile.mkstemp(suffix=".zip", dir=collector.sessions_dir)[1])
    with zipfile.ZipFile(tmp, "w") as z:
        for name, path in files.items():
            z.write(path, path.name, zipfile.ZIP_STORED if name == "video" else zipfile.ZIP_DEFLATED, 1 if name != "video" else None)
    # unlinked while open: the disk space comes back when the download ends, even if the client drops
    size, handle = tmp.stat().st_size, tmp.open("rb")
    tmp.unlink()


    def stream():
        with handle:
            while chunk := handle.read(1 << 20):
                yield chunk
            marker.touch()  # reached only when the whole file went out; a dropped client never gets here

    return Response(stream(), mimetype="application/zip", headers={
        "Content-Length": str(size), "Content-Disposition": f'attachment; filename="{session_id}.zip"'})


@app.post("/api/sessions/<session_id>/delete")
def delete_session(session_id: str):
    if not request.remote_addr.startswith(DOWNLOAD_NETS):
        return jsonify({"error": "Chỉ xóa được khi nối vào Wi-Fi của Pi"}), 403
    if not request.get_json(force=True).get("confirm"):
        return jsonify({"error": "confirm is required"}), 400
    files = _session_files(session_id)
    if files is None:
        return jsonify({"error": "Không có phiên này"}), 404
    marker = files["meta"].with_suffix("").with_suffix(".downloaded")
    if not marker.exists():
        return jsonify({"error": "Phiên này chưa được tải trọn file .zip"}), 409
    folder = files["meta"].parent
    for path in (*files.values(), marker):
        path.unlink()
    if not any(folder.iterdir()):
        folder.rmdir()  # subjects.json stays, so the person keeps the same id next time
    return jsonify({"deleted": session_id})


@app.get("/api/form_last")
def form_last():
    path = collector.last_form_path
    return jsonify(json.loads(path.read_text(encoding="utf-8")) if path.exists() else {})


@app.post("/api/session")
def create_session():
    return _ok(collector.create_session, request.get_json(force=True))


@app.post("/api/precheck")
def precheck():
    return _ok(collector.rerun_precheck)


@app.post("/api/start")
def start():
    return _ok(collector.start_recording)


@app.post("/api/label")
def label():
    return _ok(collector.set_label, request.get_json(force=True).get("label"))


@app.post("/api/shutdown")
def shutdown():
    if not request.get_json(force=True).get("confirm"):
        return jsonify({"error": "confirm is required"}), 400
    if poweroff_mode == "real":
        allowed = subprocess.run(["sudo", "-n", "-l", *POWEROFF], capture_output=True, timeout=5).returncode == 0
        if not allowed:
            return jsonify({"error": "Pi chưa cho phép tắt máy từ web (thiếu quyền sudo cho systemctl poweroff)"}), 400
    try:
        collector.begin_shutdown(poweroff_mode)
    except RuntimeError as e:
        return jsonify({"error": str(e)}), 400
    if poweroff_mode == "real":
        threading.Timer(1.5, lambda: subprocess.run(["sudo", "-n", *POWEROFF], check=False)).start()
    else:
        print("dry run: shutdown requested, nothing powered off", flush=True)
        threading.Timer(6.0, lambda: setattr(collector, "shutting_down", None)).start()
    return jsonify(collector.status())


@app.post("/api/<action>")
def simple_action(action: str):
    actions = {"mark": collector.mark, "pause": collector.pause, "resume": collector.resume,
               "next": collector.next_stage, "finish": collector.finish_early, "abort": collector.abort,
               "new": collector.new_session}
    if action == "kss_after":
        return _ok(collector.set_kss_after, request.get_json(force=True).get("value"))
    if action not in actions:
        return jsonify({"error": f"unknown action {action}"}), 404
    return _ok(actions[action])


@app.get("/frame.jpg")
def frame():
    """One preview image per request: the page polls, so a restart or a dropped link heals on the next request."""
    jpeg = collector.latest_jpeg()
    if jpeg is None:
        return Response(status=503)
    return Response(jpeg, mimetype="image/jpeg", headers={"Cache-Control": "no-store"})


def main() -> None:
    global collector, poweroff_mode
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--port", type=int, default=8000)
    ap.add_argument("--host", default="0.0.0.0", help="use 127.0.0.1 on a laptop: the page shows the live camera")
    ap.add_argument("--backend", default="rpicam", choices=["rpicam", "picamera2", "cv2"])
    ap.add_argument("--sensor", default="1296x972", help="raw sensor mode WxH (Pi backends); 2x2 binned, ISP scales to 640x480")
    ap.add_argument("--color-mode", default="gray3", choices=COLOR_MODES)
    ap.add_argument("--face-backend", default="onnx", choices=FACE_BACKENDS,
                    help="onnx: wakeguard/vision/face_onnx.py (runtime pipeline); mediapipe: Tasks API, for comparison")
    ap.add_argument("--script-scale", type=float, default=1.0, help="multiply stage durations (dry runs only)")
    ap.add_argument("--data-dir", type=Path, default=PROJECT_ROOT / "data")
    ap.add_argument("--beep-gpio", type=int, default=GPIO_BUZZER)
    ap.add_argument("--no-beep", action="store_true")
    ap.add_argument("--camera-index", type=int, default=0, help="cv2 backend only")
    ap.add_argument("--power-file", type=Path, help="dev: read power state from a text file, e.g. '0x50005 62.5'")
    ap.add_argument("--dry-poweroff", action="store_true", help="the shutdown button does not power off (always so without vcgencmd)")
    args = ap.parse_args()

    sensor = tuple(map(int, args.sensor.split("x"))) if args.backend != "cv2" else None
    source = open_source(args.backend, sensor_size=sensor) if sensor else open_source(args.backend, index=args.camera_index)
    poweroff_mode = "real" if shutil.which("vcgencmd") and not args.dry_poweroff else "dry"
    collector = Collector(
        source=source, color_mode=args.color_mode,
        sessions_dir=args.data_dir / "sessions",
        registry=SubjectRegistry(args.data_dir / "subjects.json"),
        cue=Cue(None if args.no_beep else args.beep_gpio),
        script_scale=args.script_scale,
        face_backend=args.face_backend,
        power=PowerMonitor(file_reader(args.power_file)) if args.power_file else PowerMonitor(),
    )
    collector.start()
    logging.getLogger("werkzeug").setLevel(logging.ERROR)
    print(f"Collector on http://{args.host}:{args.port}/  (poweroff={poweroff_mode}, backend={args.backend}, sensor={args.sensor}, "
          f"color_mode={args.color_mode}, face={args.face_backend}, script_scale={args.script_scale})", flush=True)
    try:
        app.run(host=args.host, port=args.port, threaded=True, use_reloader=False)
    finally:
        collector.stop()


if __name__ == "__main__":
    main()
