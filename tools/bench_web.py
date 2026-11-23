"""Browser UI for bench_capture.py: live preview, big prompts, Start button, audio cues.

Stdlib HTTP server only (no Flask in the bench venv). Open http://<pi>:<port>/ on a phone
or laptop; pressing Start also unlocks browser audio, so the page can beep while eyes are closed.
"""
from __future__ import annotations

import json
import threading
import time
from http import server
from socketserver import ThreadingMixIn

import cv2

PAGE = """<!doctype html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>WakeGuard Bench</title>
<style>
  :root { --bg:#111; --fg:#eee; --muted:#999; --open:#2e7d32; --closed:#c62828; --ready:#f9a825; --panel:#1c1c1c; }
  body { margin:0; background:var(--bg); color:var(--fg); font:16px system-ui, sans-serif; }
  main { max-width:720px; margin:0 auto; padding:16px; }
  #prompt { font-size:28px; font-weight:700; padding:16px; border-radius:8px; background:var(--panel); text-align:center; }
  #count { font-size:56px; font-weight:800; text-align:center; margin:8px 0; font-variant-numeric:tabular-nums; }
  #config { color:var(--muted); text-align:center; margin-bottom:8px; }
  img { width:100%; height:auto; border-radius:8px; background:#000; display:block; }
  button { width:100%; font-size:22px; padding:14px; margin:12px 0; border:0; border-radius:8px; background:#1565c0; color:#fff; }
  button[hidden] { display:none; }
  pre { background:var(--panel); padding:12px; border-radius:8px; overflow-x:auto; font-size:12px; }
  .open { background:var(--open) !important; } .closed { background:var(--closed) !important; } .ready { background:var(--ready) !important; color:#111; }
</style></head>
<body><main>
  <div id="config"></div>
  <div id="prompt">Connecting...</div>
  <div id="count"></div>
  <div id="sharp" style="text-align:center;color:var(--muted)"></div>
  <button id="start" hidden>Start</button>
  <img src="stream.mjpg" alt="camera preview">
  <pre id="results"></pre>
</main>
<script>
let audio = null, lastPhase = null;
function beep(n) {
  if (!audio) return;
  for (let i = 0; i < n; i++) {
    const o = audio.createOscillator(), g = audio.createGain(), t = audio.currentTime + i * 0.35;
    o.frequency.value = 880; o.connect(g); g.connect(audio.destination);
    g.gain.setValueAtTime(0.4, t); g.gain.setValueAtTime(0, t + 0.2); o.start(t); o.stop(t + 0.25);
  }
}
document.getElementById('start').onclick = async () => {
  if (!audio) audio = new (window.AudioContext || window.webkitAudioContext)();
  await fetch('start', {method: 'POST'});
};
async function poll() {
  try {
    const s = await (await fetch('status')).json();
    const p = document.getElementById('prompt');
    p.textContent = s.text; p.className = s.phase.startsWith('ready') ? 'ready' : (s.phase === 'open' || s.phase === 'closed') ? s.phase : '';
    document.getElementById('count').textContent = s.remaining > 0 ? Math.ceil(s.remaining) : '';
    document.getElementById('config').textContent = s.config;
    document.getElementById('sharp').textContent = s.sharpness === null ? '' : 'Sharpness (center): ' + s.sharpness + '  (higher = sharper)';
    document.getElementById('start').hidden = s.phase !== 'wait';
    document.getElementById('results').textContent = s.results.join('\\n\\n');
    if (s.phase !== lastPhase) {
      if (s.phase === 'open') beep(1); else if (s.phase === 'closed') beep(2); else if (s.phase === 'done' || s.phase === 'finished') beep(3);
      lastPhase = s.phase;
    }
  } catch (e) {}
  setTimeout(poll, 250);
}
poll();
</script></body></html>
""".encode()


class _Server(ThreadingMixIn, server.HTTPServer):
    allow_reuse_address = True
    daemon_threads = True


class BenchWeb:
    def __init__(self, port: int):
        self._lock = threading.Lock()
        self._frame_cond = threading.Condition()
        self._jpeg: bytes | None = None
        self._state = {"phase": "idle", "text": "Starting camera...", "config": "", "until": 0.0, "results": [],
                       "sharpness": None}
        self.start_event = threading.Event()
        srv = _Server(("", port), self._handler())
        threading.Thread(target=srv.serve_forever, daemon=True).start()

    def set(self, phase: str, text: str, seconds: float = 0, config: str | None = None) -> None:
        with self._lock:
            self._state.update(phase=phase, text=text, until=time.monotonic() + seconds)
            if config is not None:
                self._state["config"] = config

    def add_result(self, text: str) -> None:
        with self._lock:
            self._state["results"].append(text)

    def push_frame(self, rgb) -> None:
        h, w = rgb.shape[:2]
        center = cv2.cvtColor(rgb[h // 4: 3 * h // 4, w // 4: 3 * w // 4], cv2.COLOR_RGB2GRAY)
        with self._lock:  # focus aid: variance of the Laplacian on the central half of the frame
            self._state["sharpness"] = round(float(cv2.Laplacian(center, cv2.CV_64F).var()), 1)
        ok, buf = cv2.imencode(".jpg", cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR), [cv2.IMWRITE_JPEG_QUALITY, 70])
        if ok:
            with self._frame_cond:
                self._jpeg = buf.tobytes()
                self._frame_cond.notify_all()

    def _status(self) -> bytes:
        with self._lock:
            s = dict(self._state)
        s["remaining"] = max(0.0, s.pop("until") - time.monotonic())
        return json.dumps(s).encode()

    def _handler(self):
        ui = self

        class Handler(server.BaseHTTPRequestHandler):
            def log_message(self, *args):
                pass

            def _send(self, body: bytes, ctype: str) -> None:
                self.send_response(200)
                self.send_header("Content-Type", ctype)
                self.send_header("Content-Length", str(len(body)))
                self.send_header("Cache-Control", "no-store")
                self.end_headers()
                self.wfile.write(body)

            def do_GET(self):
                if self.path in ("/", "/index.html"):
                    self._send(PAGE, "text/html; charset=utf-8")
                elif self.path == "/status":
                    self._send(ui._status(), "application/json")
                elif self.path == "/stream.mjpg":
                    self.send_response(200)
                    self.send_header("Content-Type", "multipart/x-mixed-replace; boundary=FRAME")
                    self.end_headers()
                    try:
                        while True:
                            with ui._frame_cond:
                                ui._frame_cond.wait(timeout=2)
                                jpeg = ui._jpeg
                            if jpeg is None:
                                continue
                            self.wfile.write(b"--FRAME\r\nContent-Type: image/jpeg\r\n")
                            self.wfile.write(f"Content-Length: {len(jpeg)}\r\n\r\n".encode() + jpeg + b"\r\n")
                    except (BrokenPipeError, ConnectionResetError):
                        pass
                else:
                    self.send_error(404)

            def do_POST(self):
                if self.path == "/start":
                    ui.start_event.set()
                    self._send(b"{}", "application/json")
                else:
                    self.send_error(404)

        return Handler
