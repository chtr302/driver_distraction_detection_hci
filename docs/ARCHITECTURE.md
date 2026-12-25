---
status: draft
last-reviewed: 2026-11-23
---
# System architecture

## Layout rule: folder = deployment boundary
- `wakeguard/`: the product runtime, the only code deployed to the Pi. numpy, onnxruntime, opencv, flask.
  Never imports torch, pandas, mediapipe or `lab` (enforced by `tests/test_runtime_boundary.py`).
- `models/`: ONNX assets the runtime loads (`eye_gru_v3/`, `face_onnx/`); `mlp/` and `mediapipe/` are lab-only.
- `lab/`: dev machine only (torch, pandas allowed): training, datasets, evaluation, camera bench, demo, the data
  collection tool, and the old MLP app kept as baseline B1.
- `deploy/`: Dockerfile and `requirements-pi.txt` (runtime packages only), later systemd units and the ESP32 firmware.
- `tests/`: unit tests of rules and state machine, replay regression, runtime boundary.

```
wakeguard/
  app.py               product entry point: camera loop at 12 fps, self-test, camera-stall FAULT
  driver.py            the person driving: profile, alert settings, learning updates, trip log, app actions
                       (runs on the camera loop's thread; the web only queues actions)
  console.py           say(): status lines for the terminal
  monitor.py           per-frame engine without I/O: Rules (all layers) and Monitor (calibration + GRU + Rules)
  config.py            all settings of the product (settings of the old MLP version: lab/config.py)
  state_machine.py     BOOT -> SELF_TEST -> STANDBY -> CALIBRATING -> MONITORING -> DEGRADED -> FAULT
  vision/              capture.py, face_onnx.py, face_types.py, features.py (13 raw -> 15 inputs)
  model/gru_alarm.py   GRU v3 ensemble -> z, EMA
  rules/               pure functions of time in seconds, no I/O
    closure.py, drowsiness.py (L1, N arms), microsleep.py (L2/L3), distraction.py, health.py, arbiter.py
  calibration/         Face ID-style gates, driver profiles (week 3)
  learning/bandit.py   Thompson sampling over L1 arms (week 3)
  io/                  patterns.py (one rhythm per layer), hal.py (Annunciator, GpioDriver, MockDriver);
                       power.py (supply and temperature, shown on the device check page only);
                       esp32.py next
  events/              photos.py (pictures of an alert, in memory only until the driver answers);
                       log.py (writer: one JSONL per trip in logs/, decisions only, no images, trip summary),
                       trips.py (read side: trip list, alerts; appends the driver's reviews)
  web/                 server.py (Flask: live status over SSE, actions, trips, reviews, device check, camera preview),
                       preview.py (320x240 JPEG with face box and eye points, made only while a phone asks),
                       state.py (Shared queue, device check, Profiles),
                       app.html + static/app.js, app.css = phone-first product app (offline; home, history, trip
                       review, drivers, calibration, settings, device check; dark forced 18:00-06:00, optional),
                       static/ui.css = UI kit shared with lab/collect (same look)
  calibration/quality.py  camera quality gates shared with the collector's pre-check (same thresholds)
  watchdog.py          (week 2)
lab/
  training/  datasets/  camera/  demo/  collect/  kaggle/  baselines/mlp/
  eval/      alert_eval/ (rule design), replay.py (rules on out-of-fold scores), replay_video.py (whole engine on
             videos, frozen fixtures + golden outputs), run_video.py (model only, for the benchmark), gaze_eval.py

## Regression
`python3 -m pytest tests` runs unit tests, the runtime boundary test and, when fixtures exist in runs/regression
(git-ignored: they come from recordings of people), the whole engine on frozen face inputs against golden outputs.
Make fixtures: `python lab/eval/replay_video.py <videos> --save-inputs runs/regression`. Regenerate golden files only
for a change meant to alter outputs, and say so in the commit.
```

## Per-frame flow (12 fps)
camera -> `vision` (face, 13 raw features vs the driver's calibration) -> `model` (z, EMA)
-> `rules` in parallel: L1 drowsiness, L2/L3 eye closure, distraction, health (no face, camera, blind)
-> `arbiter` (one output command by priority) -> `io` (LED, buzzer), `web`, `events`.
The state machine wraps the flow: rules run only in MONITORING (L2/L3 also in CALIBRATING), and DEGRADED/FAULT are
announced, never silent. Alert rules: `docs/design/scoring-water-tank.md`. Model: `docs/design/pipeline-gru.md`.

## Trips and the web API (2026-12-04, SPEC U1)
- A trip is one file, `logs/trip_<YYYYmmdd_HHMMSS>.jsonl`. It starts when a calibration completes and no trip is
  running; it ends on "end trip", app shutdown (Ctrl+C, SIGTERM, SIGHUP) or a driver change. A recalibration by the same
  driver stays in the trip. Outside a trip nothing is logged, including L2/L3 and camera faults during calibration.
- The camera loop is the only writer. POSTs queue an action in `web/state.Shared`; reviews are appended to the
  trip's file by that loop, also after `trip_end`; the latest answer wins.
- Read: `GET /api/trips`, `/api/trips/<id>`, `/api/device`, `/api/status` (with `trip_id`, `trip_elapsed_s`,
  `trip_counts`). Write: `POST /api/trip/end`, `/api/trips/<id>/alerts/<n>/review` (`correct` | `wrong`),
  `/api/action`. The device check says `unknown` for IR lamps and power until they are measured (SPEC T6, T3).
- A trip cut off by a power loss has no `trip_end`: it is listed as `open`, its duration reaching only to the
  last record. Log files written before this change have no `trip_id` and are not listed.

## Build plan (2026-11-23, team lead + Claude; teammates work on the final product and the model benchmark)
| Week | Work | Evidence of done |
|---|---|---|
| 0 (23-25/11) | Move to this layout, no logic change; MLP out of the runtime path; boundary test | `lab.eval.run_video` on S04 gives the same per-frame decisions; `tests/` pass |
| 1 (26/11-2/12) | `rules/*`, arbiter, state machine, replay tool, unit tests; `wakeguard/app.py` on a webcam | replay gives the false alerts/h of `lab/eval/alert_eval/ncap.py` (0.65/h L1+L2). Done 2026-11-23 except the live webcam run |
| 2 (3-9/12) | `io/` (3 buzzer patterns, ESP32 heartbeat), systemd + watchdog, self-test; `web/` (SSE, driver profile, feedback buttons), `events/`; Pi timing and eye-closure-to-buzzer latency | timing table on the Pi; 240 fps video of the latency |
| 3 (10-14/12) | Face ID-style calibration; RL simulation then bandit; in-car recordings with KSS | RL convergence hours; in-car data |
| 4 (15-20/12) | Code freeze, report, benchmark table, demo rehearsal | |

## Moves of 2026-11-23 (old -> new)
`src/core/{capture,face_onnx,face_types}.py` -> `wakeguard/vision/`; `src/core/eye_features.py` ->
`wakeguard/vision/features.py`; `src/core/gru_alarm.py` -> `wakeguard/model/`; `src/core/config.py` ->
`wakeguard/config.py`; `src/core/alert_logic.py` -> `wakeguard/rules/water_tank.py`; `src/muscle/feedback.py` ->
`wakeguard/io/`; `src/models/*` -> `models/`; `src/training/*` and the training/export/Kaggle scripts of `tools/` ->
`lab/training/`; dataset scripts and `src/core/landmarker.py` -> `lab/datasets/`; evaluation scripts ->
`lab/eval/`; `tools/bench_{capture,web}.py` -> `lab/camera/`; `tools/demo_webcam.py` -> `lab/demo/`;
`src/collect` -> `lab/collect`; `kaggle/` -> `lab/kaggle/` (generated kernels keep the old layout inside);
`main.py`, `templates/`, `src/core/{models,vision}.py`, `src/muscle/head_pose.py`, `src/training/collector.py`
-> `lab/baselines/mlp/`; `Dockerfile` -> `deploy/`.
2026-12-25: `wakeguard/rules/water_tank.py` and `wakeguard/io/feedback.py` -> `lab/baselines/mlp/` (only the MLP
baseline and the webcam demo use them); the Dockerfile now runs `wakeguard.app`.
Commands: `python -m tools.X` becomes `python -m lab.<group>.X`.
