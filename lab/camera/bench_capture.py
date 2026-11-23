"""Step-0 benchmark: pick sensor mode, ISP settings, color mode and running mode on the Pi.

Every branch (color_mode x running_mode) runs on the SAME camera frame, so differences
come from the branch, not from the scene. Per camera config the subject sits still with
eyes open, then keeps eyes closed; the script reports speed, face-found ratio, eye-landmark
jitter and how well EAR / eyeBlink separate open from closed.

Usage (from the repo root):
    python lab/camera/bench_capture.py --backend rpicam --sensor 640x480 --sensor 1296x972
    python lab/camera/bench_capture.py --backend cv2                      # laptop webcam, dev only
    python lab/camera/bench_capture.py --branches rgb:video --open-s 20 --closed-s 0   # real FPS of one branch
"""
from __future__ import annotations

import argparse
import itertools
import json
import os
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from lab.collect.schema import RowBuilder, header_line  # noqa: E402
from wakeguard.vision.capture import apply_color_mode, brightness, open_source  # noqa: E402
from lab.datasets.landmarker import BLENDSHAPE_NAMES, Landmarker  # noqa: E402

LEFT_EYE = [33, 160, 158, 133, 153, 144]    # p1..p6 for EAR
RIGHT_EYE = [362, 385, 387, 263, 373, 380]
EYE_POINTS = LEFT_EYE + RIGHT_EYE
BLINK_IDX = [BLENDSHAPE_NAMES.index("eyeBlinkLeft"), BLENDSHAPE_NAMES.index("eyeBlinkRight")]
DEFAULT_BRANCHES = ["rgb:image", "rgb:video", "gray3:video", "gray3_clahe:video"]


def ear(pts: np.ndarray) -> float:
    p1, p2, p3, p4, p5, p6 = pts
    return float((np.linalg.norm(p2 - p6) + np.linalg.norm(p3 - p5)) / (2 * np.linalg.norm(p1 - p4) + 1e-9))


def separation(a: list[float], b: list[float]) -> float | None:
    """d' between two samples (positive when a > b)."""
    if len(a) < 2 or len(b) < 2:
        return None
    pooled = np.sqrt((np.var(a) + np.var(b)) / 2) + 1e-9
    return float((np.mean(a) - np.mean(b)) / pooled)


BEEP_GPIO: int | None = None  # set by --beep-gpio; active-low buzzer driven with `pinctrl`
UI = None                     # BenchWeb when --web is given
PREVIEW_EVERY = 5             # warm-up only; measured frames are all pushed (loop runs ~3 fps with 4 branches)


def beep(count: int) -> None:
    if BEEP_GPIO is None:
        return
    for _ in range(count):
        subprocess.run(["pinctrl", "set", str(BEEP_GPIO), "op", "dl"], check=False)
        time.sleep(0.15)
        subprocess.run(["pinctrl", "set", str(BEEP_GPIO), "op", "dh"], check=False)
        time.sleep(0.2)


def prompt(phase: str, text: str, seconds: int = 3) -> None:
    print(f"\a\n>>> {text}")
    beep(1 if phase == "open" else 2)
    if UI:
        UI.set(f"ready_{phase}", f"Get ready: {text}", seconds)
    for s in range(seconds, 0, -1):
        print(f"    starting in {s}...", end="\r", flush=True)
        time.sleep(1)
    print(" " * 30, end="\r")


def run_config(source, branches, open_s: float, closed_s: float, width: int, height: int,
               name: str = "") -> dict:
    if UI:
        UI.start_event.clear()  # a press only counts for this config
    source.start()
    time.sleep(2)  # let AE/AWB settle

    t0, n = time.monotonic(), 0
    while time.monotonic() - t0 < 3:
        frame = source.read()
        n += 1
        if UI and frame is not None and n % PREVIEW_EVERY == 0:
            UI.push_frame(frame.rgb)
    camera_fps = n / (time.monotonic() - t0)

    if UI:  # let the subject align the camera on the live preview, then press Start
        UI.set("wait", "Align the camera on your face (50-70 cm), then press Start", config=name)
        while not UI.start_event.is_set():
            frame = source.read()
            if frame is not None:
                UI.push_frame(frame.rgb)
    meta = source.metadata()
    camera = {k: meta.get(k) for k in ("ExposureTime", "AnalogueGain", "DigitalGain", "Lux")} if meta else {}

    landmarkers = {b: Landmarker(running_mode=b.split(":")[1]) for b in branches}
    stats = {b: {"proc_ms": [], "found": {"open": [], "closed": []}, "ear": {"open": [], "closed": []},
                 "blink": {"open": [], "closed": []}, "eye_xy": []} for b in branches}
    writer_ms, bright = [], []
    rows = RowBuilder()
    sink = tempfile.TemporaryFile("w")
    sink.write(header_line())
    t_start = None

    for phase, duration in (("open", open_s), ("closed", closed_s)):
        if duration <= 0:
            continue
        text = "EYES OPEN, sit still, look at the camera" if phase == "open" else "CLOSE YOUR EYES, keep still"
        prompt(phase, text)
        t_end = time.monotonic() + duration
        if UI:
            UI.set(phase, text, duration)
        while time.monotonic() < t_end:
            frame = source.read()
            if frame is None:
                continue
            t_start = t_start or frame.t_grab_ns
            t_ms = (frame.t_grab_ns - t_start) // 1_000_000
            bright.append(brightness(frame.rgb))
            for b in branches:
                color_mode = b.split(":")[0]
                t = time.perf_counter()
                face = landmarkers[b].detect(apply_color_mode(frame.rgb, color_mode), t_ms)
                proc = (time.perf_counter() - t) * 1000
                s = stats[b]
                s["proc_ms"].append(proc)
                s["found"][phase].append(face.found)
                if face.found:
                    xy = face.landmarks[:, :2] * (width, height)
                    s["ear"][phase].append((ear(xy[LEFT_EYE]) + ear(xy[RIGHT_EYE])) / 2)
                    s["blink"][phase].append(float(face.blendshapes[BLINK_IDX].mean()))
                    if phase == "open":
                        s["eye_xy"].append(xy[EYE_POINTS])
                if b == branches[0]:
                    t = time.perf_counter()
                    sink.write(rows.build(t_ms, face, "bench", "unlabeled", "script", "", proc, bright[-1]))
                    writer_ms.append((time.perf_counter() - t) * 1000)
            n_frames = len(stats[branches[0]]["proc_ms"])
            if UI:
                UI.push_frame(frame.rgb)
            print(f"    {phase}: {n_frames} frames", end="\r", flush=True)
    print()
    sink.close()
    source.stop()
    for lm in landmarkers.values():
        lm.close()

    result = {"camera_only_fps": round(camera_fps, 1), "camera": camera,
              "brightness_mean": round(float(np.mean(bright)), 1) if bright else None,
              "row_build_ms_mean": round(float(np.mean(writer_ms)), 2) if writer_ms else None,
              "branches": {}}
    for b, s in stats.items():
        jitter = None
        if len(s["eye_xy"]) > 2:
            jitter = float(np.median(np.abs(np.diff(np.stack(s["eye_xy"]), axis=0))))
        found_all = s["found"]["open"] + s["found"]["closed"]
        result["branches"][b] = {
            "proc_ms_mean": round(float(np.mean(s["proc_ms"])), 1),
            "proc_ms_p95": round(float(np.percentile(s["proc_ms"], 95)), 1),
            "found_open": round(float(np.mean(s["found"]["open"])), 3) if s["found"]["open"] else None,
            "found_closed": round(float(np.mean(s["found"]["closed"])), 3) if s["found"]["closed"] else None,
            "found_all": round(float(np.mean(found_all)), 3),
            "eye_jitter_px": round(jitter, 3) if jitter is not None else None,
            "ear_open": round(float(np.mean(s["ear"]["open"])), 3) if s["ear"]["open"] else None,
            "ear_closed": round(float(np.mean(s["ear"]["closed"])), 3) if s["ear"]["closed"] else None,
            "ear_dprime": separation(s["ear"]["open"], s["ear"]["closed"]),
            "blink_dprime": separation(s["blink"]["closed"], s["blink"]["open"]),
        }
    return result


def format_table(name: str, res: dict) -> str:
    lines = [f"=== {name}", f"camera-only fps {res['camera_only_fps']} | camera {res['camera']} | "
          f"brightness {res['brightness_mean']} | row build {res['row_build_ms_mean']} ms"]
    cols = ["proc_ms_mean", "proc_ms_p95", "found_open", "found_closed", "eye_jitter_px", "ear_dprime", "blink_dprime"]
    lines.append(f"{'branch':<20}" + "".join(f"{c:>15}" for c in cols))
    for b, r in res["branches"].items():
        cells = [r[c] if not isinstance(r[c], float) else round(r[c], 2) for c in cols]
        lines.append(f"{b:<20}" + "".join(f"{str(v):>15}" for v in cells))
    return "\n".join(lines)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--backend", default="rpicam", choices=["rpicam", "picamera2", "cv2"])
    ap.add_argument("--sensor", action="append", help="raw sensor mode WxH, repeatable (Pi backends only)")
    ap.add_argument("--nr", action="append", help="denoise: rpicam auto|off|cdn_off|cdn_fast|cdn_hq (picamera2: HighQuality...), repeatable")
    ap.add_argument("--tuning", action="append", help="tuning file, e.g. ov5647_noir.json, repeatable")
    ap.add_argument("--branches", nargs="+", default=DEFAULT_BRANCHES, help="color_mode:running_mode")
    ap.add_argument("--open-s", type=float, default=10)
    ap.add_argument("--closed-s", type=float, default=8)
    ap.add_argument("--width", type=int, default=640)
    ap.add_argument("--height", type=int, default=480)
    ap.add_argument("--beep-gpio", type=int, help="active-low buzzer GPIO for cues (1 beep = eyes open, 2 = close, 3 = config done)")
    ap.add_argument("--web", type=int, metavar="PORT", help="serve a browser UI (preview, prompts, Start button) on PORT")
    args = ap.parse_args()
    global BEEP_GPIO, UI
    BEEP_GPIO = args.beep_gpio
    if args.web:
        from lab.camera.bench_web import BenchWeb
        UI = BenchWeb(args.web)
        print(f"Web UI on http://{os.uname().nodename}.local:{args.web}/")

    sensors = [tuple(map(int, s.split("x"))) for s in args.sensor] if args.sensor else [None]
    nrs = args.nr or [None]
    tunings = args.tuning or [None]
    if args.backend == "cv2":
        sensors, nrs, tunings = [None], [None], [None]

    report = {"time": time.strftime("%Y-%m-%dT%H:%M:%S%z"), "host": os.uname().nodename,
              "branches": args.branches, "configs": []}
    for sensor, nr, tuning in itertools.product(sensors, nrs, tunings):
        source = open_source(args.backend, width=args.width, height=args.height,
                             sensor_size=sensor, noise_reduction=nr, tuning=tuning)
        info = source.info()
        name = f"sensor={info['sensor_mode']} nr={info['noise_reduction']} tuning={info['tuning']}"
        print(f"\n##### config: {name}")
        res = run_config(source, args.branches, args.open_s, args.closed_s, args.width, args.height, name)
        res["source"] = info
        report["configs"].append(res)
        table = format_table(name, res)
        print("\n" + table)
        beep(3)
        if UI:
            UI.add_result(table)
            UI.set("done", "Config done. Rest a moment.")

    out_dir = ROOT / "data" / "bench"
    out_dir.mkdir(parents=True, exist_ok=True)
    out = out_dir / f"bench_{time.strftime('%Y%m%d-%H%M%S')}.json"
    out.write_text(json.dumps(report, indent=2, default=str))
    print(f"\nSaved {out}")
    if UI:
        UI.set("finished", f"All configs done. Saved {out.name}")
        time.sleep(3)  # let the page fetch the final status


if __name__ == "__main__":
    main()
