"""Live test of the final GRU v3 ensemble on a laptop webcam (dev machine only, no GPIO).

    python -m lab.demo.demo_webcam                 # window: camera + status panel + 20 s graph
    python -m lab.demo.demo_webcam --seconds 40 --no-window   # headless smoke test, prints a line per second

Same path as the product: frame -> gray3 -> FaceOnnx -> 13 raw features -> per-driver baseline -> 15 inputs
-> GruAlarm (3 ONNX models, offset, EMA, delta) -> AlertManager (+5 / -2, warning 50, critical 100).
Start: sit AWAKE and look at the screen for CALIB_S seconds. Those frames give the feature baseline, then they are
replayed through the GRU to give each model's offset (training did the same with one calibration stretch).
A calibration taken while drowsy hides the drowsiness, so recalibrate (key r) only when awake.
Frames are processed at 12 fps (the training rate); the camera's extra frames are dropped.
Panel (right of the camera): state, face found, processed fps and time per frame, tank bar (lines at 50 / 100),
drowsiness score bar (line at delta), eye closure and head angles vs calibration, and a 20 s graph of both.
Keys: q quit, r recalibrate; marks "what I am doing now": 1 eyes open or squinting, 2 eyes really closed, 0 clear.
Every run is saved on exit to runs/demo/<time>.npz: calibration raw features and baseline, then per live frame
t, face, the 15 inputs, z (before smoothing), EMA, drowsy, tank, level and the mark, for offline analysis.
Caveats: a laptop RGB webcam at eye level is not the car's IR camera; treat what you see as a pipeline check.
"""
from __future__ import annotations

import argparse
import collections
import time
from pathlib import Path

import cv2
import numpy as np

from wakeguard.rules.water_tank import AlertManager
from wakeguard.vision.capture import Cv2Source, apply_color_mode
from wakeguard.config import MAX_SCORE, THRESHOLD_LV1, THRESHOLD_LV2
from wakeguard.vision.features import BLEND_FEATURES, EAR_POINTS, EyeFeatureStream, baseline, raw_features
from wakeguard.vision.face_onnx import FaceOnnx
from wakeguard.vision.face_types import BLENDSHAPE_NAMES
from wakeguard.model.gru_alarm import GruAlarm
from json import dumps as json_dumps

FPS = 12
CALIB_S = 30.0
GRAPH_S = 20
BLEND_IDX = [BLENDSHAPE_NAMES.index(n) for n in BLEND_FEATURES]
PANEL_W = 520
WIN_H = 680
# BGR
GREEN, YELLOW, RED, CYAN, WHITE, GREY, DARK = (0, 170, 0), (0, 200, 255), (0, 0, 255), (255, 200, 0), (255, 255, 255), (150, 150, 150), (30, 30, 30)
LEVEL = {0: ("AN TOAN", GREEN), 1: ("CANH BAO", YELLOW), 2: ("NGUY HIEM", RED)}
FONT = cv2.FONT_HERSHEY_SIMPLEX


def face_inputs(res):
    """FaceResult -> (blend (8,), eye_xy (12, 2), tf (16,)) or None."""
    if not res.found:
        return None
    return (res.blendshapes[BLEND_IDX].astype(np.float64), res.landmarks[EAR_POINTS, :2].astype(np.float64),
            res.matrix.reshape(16).astype(np.float64))


def text(img, s, x, y, col=WHITE, scale=0.55, thick=1):
    cv2.putText(img, s, (x, y), FONT, scale, col, thick, cv2.LINE_AA)


def hbar(img, x, y, w, h, frac, col, marks=()):
    """Horizontal bar 0..1 with vertical marks (fractions)."""
    cv2.rectangle(img, (x, y), (x + w, y + h), GREY, 1)
    cv2.rectangle(img, (x + 1, y + 1), (x + 1 + int((w - 2) * float(np.clip(frac, 0, 1))), y + h - 1), col, -1)
    for m, c in marks:
        mx = x + int(w * m)
        cv2.line(img, (mx, y - 3), (mx, y + h + 3), c, 2)


def graph(img, x, y, w, h, series, lo, hi, lines):
    """series: list of (values, colour); lines: list of (value, colour, label)."""
    cv2.rectangle(img, (x, y), (x + w, y + h), GREY, 1)
    to_y = lambda v: int(y + h - (np.clip(v, lo, hi) - lo) / (hi - lo) * h)
    for v, c, lab in lines:
        cv2.line(img, (x, to_y(v)), (x + w, to_y(v)), c, 1)
        text(img, lab, x + w - 40, to_y(v) - 3, c, 0.4)
    n = GRAPH_S * FPS
    for vals, c in series:
        v = list(vals)
        if len(v) < 2:
            continue
        pts = [(x + int(w * (n - len(v) + i) / n), to_y(val)) for i, val in enumerate(v) if val is not None]
        if len(pts) > 1:
            cv2.polylines(img, [np.array(pts, np.int32)], False, c, 2)


def draw_panel(h, st) -> np.ndarray:
    p = np.full((h, PANEL_W, 3), DARK, np.uint8)
    x, w = 15, PANEL_W - 30
    if st["state"] != "live":
        text(p, "DANG HIEU CHUAN", x, 38, CYAN, 0.85, 2)
        text(p, "Ngoi tinh tao, nhin vao man hinh", x, 70)
        hbar(p, x, 85, w, 20, st["calib_frac"], CYAN)
        text(p, f"con {st['calib_left']:.0f} s   |   thay mat {st['calib_face']:.0%} so khung", x, 130)
        text(p, f"Mat: {'CO' if st['face'] else 'KHONG THAY'}", x, 175, GREEN if st['face'] else RED, 0.6, 2)
        text(p, f"{st['fps']:.1f} khung/s, {st['ms']:.0f} ms/khung", x + 210, 175, GREY, 0.45)
        text(p, "30 s nay dung lam moc 'tinh tao' cua rieng ban:", x, 225, GREY, 0.45)
        text(p, "do mo mat, goc dau, diem cua model.", x, 247, GREY, 0.45)
        text(p, "Sau do moi so sanh deu la 'khac bao nhieu so voi moc'.", x, 269, GREY, 0.45)
        text(p, "q: thoat   r: hieu chuan lai (chi khi tinh tao)", x, h - 12, GREY, 0.45)
        return p
    name, col = LEVEL[st["level"]]
    cv2.rectangle(p, (0, 0), (PANEL_W, 54), col, -1)
    text(p, name, x, 38, WHITE, 1.0, 2)
    text(p, "khung: BUON NGU" if st["drowsy"] else "khung: binh thuong", PANEL_W - 200, 35, WHITE, 0.55, 2)
    y = 85
    text(p, f"Mat: {'CO' if st['face'] else 'KHONG THAY'}", x, y, GREEN if st['face'] else RED, 0.6, 2)
    text(p, f"{st['fps']:.1f} khung/s, {st['ms']:.0f} ms/khung", x + 210, y, GREY, 0.45)

    y += 38
    text(p, f"Be nuoc: {st['score']:.0f}   (vach vang 50 = canh bao, do 100 = nguy hiem)", x, y, WHITE, 0.45)
    tank_col = RED if st["score"] >= THRESHOLD_LV2 else YELLOW if st["score"] >= THRESHOLD_LV1 else GREEN
    hbar(p, x, y + 8, w, 20, st["score"] / MAX_SCORE, tank_col,
         [(THRESHOLD_LV1 / MAX_SCORE, YELLOW), (THRESHOLD_LV2 / MAX_SCORE, RED)])
    text(p, "khung buon ngu +5, khung binh thuong -2", x, y + 46, GREY, 0.4)

    y += 78
    lo, hi, d = -6.0, 8.0, st["delta"]
    s = st["ema"]
    text(p, f"Diem buon ngu: {'-' if s is None else f'{s:+.2f}'}   (vach vang = nguong {d:+.1f})", x, y, WHITE, 0.45)
    hbar(p, x, y + 8, w, 20, 0 if s is None else (s - lo) / (hi - lo), RED if st["drowsy"] else GREEN,
         [((d - lo) / (hi - lo), YELLOW)])
    text(p, "diem lam muot ~0.7 s; vuot nguong thi khung do tinh la buon ngu", x, y + 46, GREY, 0.4)

    y += 80
    r = st["rel"]
    text(p, "So voi luc hieu chuan:", x, y, GREY, 0.45)
    if r is not None:
        text(p, f"nham mat trai {r[0]:+.2f}  phai {r[1]:+.2f}  (0 = nhu luc tinh)", x, y + 22, WHITE, 0.45)
        text(p, f"dau: cui {r[10]:+.0f}  quay {r[11]:+.0f}  nghieng {r[12]:+.0f} do", x, y + 44, WHITE, 0.45)
    else:
        text(p, "khong thay mat", x, y + 22, RED, 0.45)

    y += 72
    gh = (h - y - 64) // 2 - 12
    text(p, f"Diem buon ngu, {GRAPH_S} s gan nhat", x, y, GREY, 0.45)
    graph(p, x, y + 8, w, gh, [(st["hist_ema"], RED)], lo, hi, [(d, YELLOW, "nguong")])
    y2 = y + gh + 30
    text(p, f"Be nuoc, {GRAPH_S} s gan nhat", x, y2, GREY, 0.45)
    graph(p, x, y2 + 8, w, gh, [(st["hist_tank"], CYAN)], 0, MAX_SCORE,
          [(THRESHOLD_LV1, YELLOW, "50"), (THRESHOLD_LV2, RED, "100")])
    text(p, "danh dau: 1 = mat mo / nheo,  2 = nham that,  0 = bo", x, h - 34, GREY, 0.42)
    text(p, f"q thoat   r hieu chuan lai        dang danh dau: {st['mark']}", x, h - 12, YELLOW if st['mark'] else GREY, 0.42)
    return p


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--camera", type=int, default=0)
    ap.add_argument("--model", default="models/eye_gru_v3")
    ap.add_argument("--seconds", type=float, default=0, help="stop after this many seconds once live (0 = until q)")
    ap.add_argument("--no-window", action="store_true")
    ap.add_argument("--color", default="gray3", help="gray3 (as the training data) or rgb")
    a = ap.parse_args()

    cam = Cv2Source(index=a.camera, width=640, height=480)
    cam.start()
    face = FaceOnnx()
    alarm = GruAlarm(a.model)
    hist_ema = collections.deque(maxlen=GRAPH_S * FPS)
    hist_tank = collections.deque(maxlen=GRAPH_S * FPS)
    proc_times = collections.deque(maxlen=FPS * 2)
    tick_times = collections.deque(maxlen=FPS * 2)

    def restart():
        return "calib", [], time.monotonic()

    state, calib, t_start = restart()
    t_live = None
    log = {k: [] for k in ("t", "face", "x", "z", "ema", "drowsy", "tank", "level", "mark")}
    calib_log = {}
    mark = 0
    next_t = t_start
    stream = am = None
    last_print = 0.0
    score, level, drowsy, rel = 0.0, 0, False, None
    print(f"calibrating: stay awake and look at the camera for {CALIB_S:.0f} s", flush=True)
    while True:
        fr = cam.read()
        if fr is None:
            continue
        now = time.monotonic()
        if now < next_t:
            continue
        next_t += 1 / FPS
        if now - next_t > 0.5:  # fell behind (slow frame): resync instead of bursting
            next_t = now + 1 / FPS
        tick_times.append(now)
        t0 = time.perf_counter()
        t_ms = (now - t_start) * 1000
        img = apply_color_mode(fr.rgb, a.color)
        res = face.detect(img)
        inp = face_inputs(res)
        h, w = img.shape[:2]

        if state == "calib":
            calib.append((inp, t_ms))
            if now - t_start >= CALIB_S:
                found = np.array([c[0] is not None for c in calib])
                if found.mean() < 0.5:
                    print(f"face in only {found.mean():.0%} of calibration frames; starting over", flush=True)
                    state, calib, t_start = restart()
                    continue
                raw = np.stack([raw_features(c[0][0][None], c[0][1][None], c[0][2][None], w, h)[0]
                                if c[0] is not None else np.zeros(13) for c in calib])
                base = baseline(raw, found)
                calib_log = {"calib_raw": raw, "calib_found": found, "baseline": base}
                stream, am = EyeFeatureStream(base, w, h), AlertManager()
                alarm.reset()
                for c, tm in calib:  # replay: the GRU takes its offsets from the same awake stretch
                    x = stream.step(*c, found=True, t_ms=tm) if c is not None else np.zeros(15, np.float32)
                    alarm.step(x, c is not None)
                state, t_live = "live", now
                hist_ema.clear(), hist_tank.clear()
                print(f"calibrated on {found.sum()} face frames; live", flush=True)
        else:
            x = stream.step(*inp, found=True, t_ms=t_ms) if inp is not None else np.zeros(15, np.float32)
            drowsy = alarm.step(x, inp is not None)
            score, level = am.update(is_distracted=drowsy, head_pose_ok=True)
            rel = x[:13] if inp is not None else None
            hist_ema.append(alarm.s)
            hist_tank.append(score)
            for k, v in (("t", now - t_live), ("face", inp is not None), ("x", x), ("z", alarm.last_z),
                         ("ema", alarm.s), ("drowsy", drowsy), ("tank", score), ("level", level), ("mark", mark)):
                log[k].append(np.nan if v is None else v)
        proc_times.append((time.perf_counter() - t0) * 1000)

        if now - last_print >= 1.0:
            last_print = now
            s = alarm.s if alarm.s is not None else float("nan")
            print(f"{now - t_start:6.1f}s {state:5s} face {inp is not None} ema {s:+.2f} (delta "
                  f"{alarm.rule['delta']:+.1f}) drowsy {drowsy} tank {score:5.1f} level {LEVEL[level][0]}",
                  flush=True)
        if not a.no_window:
            view = cv2.cvtColor(img, cv2.COLOR_RGB2BGR)
            if res.found:
                for px, py in (res.landmarks[EAR_POINTS, :2] * [w, h]).astype(int):
                    cv2.circle(view, (int(px), int(py)), 2, CYAN, -1)
            fps = (len(tick_times) - 1) / (tick_times[-1] - tick_times[0]) if len(tick_times) > 1 else 0.0
            st = {"state": state, "level": level, "drowsy": drowsy, "face": inp is not None, "fps": fps,
                  "ms": float(np.median(proc_times)), "score": score, "ema": alarm.s if state == "live" else None,
                  "delta": float(alarm.rule["delta"]), "rel": rel if state == "live" else None,
                  "hist_ema": hist_ema, "hist_tank": hist_tank,
                  "calib_frac": min(1.0, (now - t_start) / CALIB_S), "calib_left": max(0.0, CALIB_S - (now - t_start)),
                  "mark": mark, "calib_face": np.mean([c[0] is not None for c in calib]) if calib else 0.0}
            canvas = np.zeros((max(WIN_H, h), w, 3), np.uint8)
            canvas[:h] = view
            cv2.imshow("WakeGuard GRU v3", np.hstack([canvas, draw_panel(canvas.shape[0], st)]))
            key = cv2.waitKey(1) & 0xFF
            if key == ord("q"):
                break
            if key in (ord("1"), ord("2")):
                mark = int(chr(key))
                print(f"mark {mark}", flush=True)
            elif key == ord("0"):
                mark = 0
            if key == ord("r"):
                state, calib, t_start = restart()
                next_t, score, level, drowsy, rel = t_start, 0.0, 0, False, None
                print("recalibrating", flush=True)
        if a.seconds and t_live is not None and now - t_live >= a.seconds:
            break
    cam.stop()
    cv2.destroyAllWindows()
    if log["t"]:
        out = Path("runs/demo") / time.strftime("%Y%m%d_%H%M%S.npz")
        out.parent.mkdir(parents=True, exist_ok=True)
        np.savez(out, **{k: np.array(v) for k, v in log.items()}, **calib_log,
                 rule=json_dumps(alarm.rule))
        print(f"saved {len(log['t'])} live frames to {out}", flush=True)


if __name__ == "__main__":
    main()
