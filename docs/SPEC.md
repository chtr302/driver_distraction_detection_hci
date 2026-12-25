---
status: draft (awaiting team lead approval)
last-reviewed: 2026-11-28
---
# E05_DDD: implementation spec for the remaining work

Audience: coding sessions (Claude Sonnet) that implement one task each, and the team lead who approves them.
Deadline: 20 Dec 2026 (thesis). State on 2026-11-28: branch `refactor/layout`, 10 commits not yet pushed or merged.

## 0. Read before any task
- `CLAUDE.md` (hard constraints), `docs/ARCHITECTURE.md` (layout, per-frame flow), and only the design doc named in
  the task. Overview picture: `docs/diagrams/wakeguard-overview.html`.
- Hard rules, every task:
  1. `wakeguard/` is the only code deployed to the Pi: numpy, onnxruntime, opencv, flask. Never import torch,
     pandas, mediapipe, sklearn or `lab` there (`tests/test_runtime_boundary.py` enforces it).
  2. Safety: L2/L3 (eye closure) and the no-face / fault rules are never disabled, never muted, never tuned by
     adaptation. Adaptation may move only bounded L1 parameters (`wakeguard/config.py` `L1_BOUNDS`).
  3. Rules are pure functions of time in seconds (no frame counts, no I/O). Hardware sits behind `wakeguard/io`.
  4. Evaluation is leave-one-person-out; report false alerts per hour and reach, not only frame accuracy.
  5. No training on the dev laptop (Kaggle only). Light evaluation is fine.
- Guardrails (installed 2026-11-28, `c726a97`); a session never weakens them:
  - **Safety lock** (`dev/protect.py`, `tests/protected.json`, `tests/test_protected.py`): fingerprints of the
    safety files (closure, microsleep, arbiter, health, state machine, buzzer patterns, GRU runtime, models, the
    safety tests) and the safety settings in `wakeguard/config.py`. Touching any of them fails the tests. A task that
    must change one says so in its spec; the session then runs `python3 dev/protect.py --update` in a separate commit
    titled `safety: <what and why>`, and the team lead approves that commit explicitly.
  - **Acceptance tests come first and are read-only for the session**: new behaviour gets new test files
    (`tests/test_<task>.py`) written or approved by the reviewer; existing protected tests are never edited.
  - **Golden replay is mandatory**: the pre-commit hook (`dev/hooks/pre-commit`, installed with
    `sh dev/install-hooks.sh`, shared by all worktrees) runs the whole suite with `REQUIRE_GOLDEN=1` against the main
    clone's `runs/regression`. Never commit with `--no-verify`.
  - Diff budget about 300 changed lines per task; larger work is split.
- Working rules:
  - One task = one session = one branch from `refactor/layout` (`task/<id>-<slug>`), in its own worktree.
  - Commit on that branch only. Do not push, do not merge, do not touch files outside the task's "Files" list
    without saying why in the report. No `Co-Authored-By` lines.
  - Done means: `python3 -m pytest tests` passes, `python3 lab/eval/replay_video.py --check runs/regression` is OK
    (or the task explains why golden files changed), the acceptance commands below were run and their output is in
    the report, and every doc the change contradicts is updated.
  - A doc marked `status: stub` or an item marked NEEDS DECISION: stop and ask; do not invent hardware details.
  - Report in English: what changed, evidence (command + output), open questions.

## 1. Task list

| ID | Task | Status | Depends on | Size |
|---|---|---|---|---|
| T1 | Pi deployment: slim image, systemd unit, watchdog | READY | — | M |
| T2 | Pi benchmark script (latency per stage, CPU, RAM, temperature) | READY | — | S |
| T3 | Power and thermal health in the runtime | READY | — | S |
| T4 | VATS distraction rule (silent) | READY | — | S |
| T5 | RL offline simulation (convergence) | READY | — | M |
| T6 | ESP32 link (IR lamps, heartbeat) | NEEDS DECISION | team lead: wiring, protocol | M |
| T7 | Face ID-style calibration | NEEDS DECISION | team lead: dashboard approval, design below | L |
| T8 | RL in the runtime (bandit over L1 arms) | BLOCKED | T5 results + approval | M |
| T9 | Distraction on labelled data (DMD) | BLOCKED | team lead registers for DMD | M |
| U1 | App backend: trips, reviews, device check | READY after D1-D3 | — | M |
| U2 | App frontend: shell, home, history, trip detail | after U1 | U1 | M |
| U3 | App frontend: drivers, calibration, settings, device check | after U2 | U2 | M |
| C1 | Calibration, quality-gated | READY (parallel with U1) | — | M |

Parallel-safe: T1, T2, T3, T4, T5 touch disjoint files (see each "Files"); T3 and T1 both read
`wakeguard/config.py`: T3 owns its edits there, T1 must not edit it.

---

## T1. Pi deployment: slim image, systemd unit, watchdog
**Why.** The product must start by itself when the car powers the Pi, restart if it hangs, and ship nothing from
`lab/` (MediaPipe, MLP). Done 2026-12-25: steps 1 and 2 (requirements, Dockerfile). Not done: watchdog, systemd unit.

**Files (owned):** `deploy/Dockerfile`, `deploy/requirements-pi.txt` (new), `deploy/wakeguard.service` (new),
`deploy/README.md` (new), `wakeguard/watchdog.py` (new), `wakeguard/app.py` (only: call the watchdog each loop),
`tests/test_watchdog.py` (new).

**Do.**
1. `deploy/requirements-pi.txt`: flask, numpy<2, onnxruntime, opencv-python-headless, RPi.GPIO (Pi only).
   No mediapipe, no protobuf pin unless onnxruntime needs it (check and say).
2. `deploy/Dockerfile`: copy only `wakeguard/` and `models/eye_gru_v3`, `models/face_onnx`;
   `CMD ["python", "-m", "wakeguard.app", "--backend", "rpicam"]`; port 5051. Build context = repo root
   (`docker build -f deploy/Dockerfile .`).
3. `wakeguard/watchdog.py`: systemd notify without new dependencies: if `NOTIFY_SOCKET` is set, send
   `READY=1` once after self-test and `WATCHDOG=1` at most every `WatchdogSec/2` from the camera loop
   (a datagram to the unix socket; abstract sockets start with `@`). No-op when the variable is absent.
   The loop pings only while frames are processed or the camera-stall FAULT is being announced, so a hung
   process stops pinging and systemd restarts it.
4. `deploy/wakeguard.service`: `Type=notify`, `WatchdogSec=10`, `Restart=always`, `RestartSec=2`,
   runs as a non-root user in group `gpio,video`, `WorkingDirectory` = install dir, logs to journald.
5. `deploy/README.md`: install steps on Raspberry Pi OS (venv or Docker), enable the service, read logs.

**Acceptance.**
- `tests/test_watchdog.py`: with a temporary unix datagram socket as `NOTIFY_SOCKET`, `READY=1` arrives once,
  `WATCHDOG=1` is rate-limited, nothing is sent when the variable is unset.
- `python3 -m pytest tests` passes; `grep -E "lab|mediapipe" deploy/Dockerfile` finds nothing.
- On the Pi (team, later): `systemctl status wakeguard` active; `kill -STOP <pid>` → restarted within ~10 s.

**Out of scope:** hardware watchdog (`/dev/watchdog`), OTA updates, kiosk browser setup.

---

## T2. Pi benchmark script
**Why.** The thesis requirement is keeping up with 12 fps on the Pi 4 (≤ 83 ms per frame; first measured 2026-12-04,
see pipeline-gru.md "Pi 4 timing"). The report needs a
table: time per stage, CPU, memory, temperature, on the same video for every run.

**Files (owned):** `lab/eval/bench_pi.py` (new), `tests/test_bench_pi.py` (new, smoke only),
`docs/design/pipeline-gru.md` (append a "Pi benchmark" section with the command; numbers come later).

**Do.**
- Input: a video file (`wakeguard.vision.capture.VideoFileSource`, `realtime=False`) or a live backend; duration
  or frame count; `--threads` for onnxruntime.
- Per frame, time separately: color conversion, `FaceOnnx.detect`, feature extraction, GRU step, rules + arbiter
  (`wakeguard.monitor.Monitor` internals may be timed by wrapping, not by editing `wakeguard/`).
- Every 1 s sample: process CPU %, RSS MB (from `/proc/self` on Linux, `resource` elsewhere; no psutil),
  SoC temperature and throttle flags via `vcgencmd` when present.
- Output: JSON summary (median, p95, max per stage; end-to-end; fps achieved; CPU; RSS; temp max; throttled yes/no;
  machine info) and an optional per-frame CSV. Print one line per second while running.
- Must import only runtime packages so it also runs from a Pi venv built from `deploy/requirements-pi.txt`.

**Acceptance.** On the dev Mac: `python3 lab/eval/bench_pi.py --video <any S0x mp4> --seconds 20 --out runs/bench`
prints per-second lines and writes the JSON; the smoke test runs 3 s on a synthetic video (black frames are fine).

---

## T3. Power and thermal health in the runtime
**Status 2026-12-25:** display only. `wakeguard/io/power.py` shows supply and temperature on the device check page;
DEGRADED and the shared module with the collector are not done.

**Why.** A sagging supply or a throttled CPU breaks the 12 fps timing that L2/L3 rely on. The collector already
reads `vcgencmd get_throttled` (`lab/collect/power.py`); the product must too, and must say so (DEGRADED), never
silently run slow.

**Files (owned):** `wakeguard/io/power.py` (new, moved logic), `lab/collect/power.py` (becomes a thin import of
the moved module; collector behaviour unchanged), `wakeguard/rules/health.py`, `wakeguard/monitor.py` (pass the
power reading into Rules), `wakeguard/config.py` (POWER_* constants), `tests/test_power.py` (new),
`docs/design/hardware.md` (one paragraph).
**Safety lock:** `wakeguard/rules/health.py` is protected: the change to it goes in its own `safety:` commit with the
manifest update, for explicit approval.

**Do.**
- Move `assess()` and the polling thread into `wakeguard/io/power.py` without changing thresholds
  (temp warn 70 °C, bad 80 °C, bit masks). Keep the `--power-file` test hook.
- Health: `power_bad` (undervolt now, throttled now, or ≥ 80 °C) → DEGRADED with message
  "Nguồn/nhiệt: hệ thống chạy chậm"; recover after 10 s of OK. Event names `power_bad` / `power_ok`.
- Laptop (no vcgencmd): reading "unavailable", no state change.

**Acceptance.** Unit tests for `assess()` (same outputs as before for a table of raw values) and for the
DEGRADED transition with a fake reading; collector imports still work (`python3 -c "import lab.collect.app"`);
regression check OK.

---

## T4. VATS distraction rule (silent)
**Why.** Euro NCAP short distraction: glances away accumulating 10 s within 30 s, reset by ≥ 2 s on the road.
Reference rate in naturalistic driving: 0.21 events/h (scoring-water-tank.md, research 2026-11-24). Ship it silent
like the long-glance rule, so the code is ready when better gaze input arrives.

**Files (owned):** `wakeguard/rules/distraction.py`, `wakeguard/config.py` (VATS_* only),
`tests/test_vats.py` (new; `tests/test_rules.py` is protected), `docs/design/scoring-water-tank.md` (distraction section).

**Do.** Reuse `Distraction.off_road()`. Keep a 30 s window of off-road time; onset when the sum ≥ 10 s; any
continuous on-road stretch ≥ 2 s clears the window. Event name `vats`. Never drives the arbiter while
`DISTRACTION_ALERTS` is False. Measure it with the same data as the long-glance rule (a script in `lab/eval/`, or
extend `lab/eval/replay.py` output) and write the rate per hour per source into the doc.

**Acceptance.** Unit tests: 10 × (1.2 s away, 1.0 s on road) fires once; a 2 s on-road gap resets; silent while
`DISTRACTION_ALERTS=False`. Measured rates in the doc.

---

## T5. RL offline simulation
**Why.** Before writing any RL in the product we must know whether it can learn anything in the time a driver
gives it (about one L1 alert per hour). If it needs hundreds of hours, the thesis presents RL as a simulation study
and the product keeps arm A2.

**Design (agreed in chat 2026-11-23, to be written into `docs/design/feedback-learning.md`):**
- Arms = the four L1 settings in `wakeguard/rules/drowsiness.py` `DEFAULT_ARMS` (A1–A4), all evaluated every frame;
  only the chosen arm sounds; one feedback updates every arm (full information about which arms fired).
- Rewards: "Hữu ích" → fired +1 / silent −5; validated "Báo sai" → fired −1 / silent +1; L2/L3 with no L1 in the
  previous 5 min → silent −5; L2/L3 after L1 fired → fired +1. "Báo sai" is ignored if EMA > delta at the press or
  L2 follows within 2 min.
- Beta-Bernoulli per arm with weighted updates; prior favouring A2; Thompson sample once per trip.

**Files (owned):** `lab/eval/rl_sim.py` (new), `docs/design/feedback-learning.md` (rewrite: status draft).

**Do.**
- Simulated drivers = people in the out-of-fold data (`lab/eval/alert_eval/ncap.py` groups: per person, their
  sessions concatenated into trips). Feedback is generated from the true labels: an alert on drowsy data → "Hữu ích"
  with probability p_press (try 0.3, 0.6, 1.0); on awake data → "Báo sai" with p_press.
- Per person and per p_press: hours of driving until the posterior mean picks that person's best arm (best = highest
  reward on all of that person's data), regret vs always-A2, false alerts/h and reach of the chosen policy.
- Use `wakeguard.rules.drowsiness.L1Arm` for the arms (the product code), not a copy.

**Acceptance.** `python lab/eval/rl_sim.py` prints a table (people × p_press: hours to converge, regret) and writes
JSON to `runs/rl_sim/`; the doc states the conclusion in one paragraph with the numbers.

---

## T6. ESP32 link — NEEDS DECISION
**Why.** The IR lamps are driven by the ESP32; if they fail at night the camera is blind and the product must enter
FAULT/DEGRADED. Today the Pi does not know the lamps' state.

**Proposal for the team lead to accept or change:**
- Pi UART (GPIO14/15, 115200 8N1) ↔ ESP32 UART2; shared GND.
- Pi → ESP32 every 1 s: `HB <seq> <lamp_pct>\n`. ESP32 → Pi: `OK <seq> <lamp_ma> <temp_c>\n`.
- ESP32 turns the lamps off if no heartbeat for 5 s (no lamps without a monitor); Pi enters DEGRADED
  "Đèn hồng ngoại không phản hồi" after 3 s without `OK`.
- Pi side: `wakeguard/io/esp32.py` with a fake serial port for tests; firmware in `deploy/firmware/esp32/`.
**Questions:** wiring and pins on the board, lamp current sensing (yes/no), who writes the firmware.

---

## T7. Face ID-style calibration — NEEDS DECISION
**Why.** Today calibration is "the first 30 s, restart if the face is seen < 50%". A bad calibration (looking down,
squinting, dark cabin) shifts every later score; it can hide real drowsiness.

**Proposal (from 2026-11-24, not yet approved):**
1. Straight 10 s: only frames that pass the gates count (face found, face size, |yaw| and |pitch| < 10°, eyes open,
   brightness 40–220 via `wakeguard/calibration/quality.py`); the ring fills only on good frames.
2. Pose ring ~10 s: small turns left/right/up/down to record this driver's normal head range (later: personal
   distraction thresholds).
3. Awake driving 20 s for the GRU offset (as today).
4. Fail after 60 s without enough good frames: show the failing gate; never fall back silently.
5. After calibration: slow offset refinement while clearly awake, clamped ±1 logit; a validated "Báo sai" adds the
   recent window to the reference.
**Questions:** approve the dashboard look first (screenshots of 2026-11-24); keep or drop step 2; is a camera preview
on the calibration screen acceptable (privacy: Pi access point only)?
**Decided 2026-12-05 (team lead):** yes. Calibration screen shows the preview by default ("Ẩn hình camera" hides it);
a "Xem camera trên trang chủ" setting, per phone, default off, adds it to the home page. Memory only, no disk, made
only while asked (`wakeguard/web/preview.py`, `GET /api/preview.jpg`).

---

## T8. RL in the runtime — BLOCKED on T5
Bandit over `Drowsiness` arms, posterior stored in the driver profile (`profiles/<name>.json`), arm chosen at trip
start, feedback from the dashboard buttons through the existing event log fields (`last_alert`, `arm`, `ema`).
Spec written after T5's numbers.

## T9. Distraction on DMD — BLOCKED on data
Team lead registers at Vicomtech for DMD (RGB, 14 unrestricted subjects). Then: extract with the product face
pipeline, measure the head rule and VATS on gaze-zone labels, then MobileGaze INT8 ONNX (accuracy, Pi latency).

---

## 1b. Product app (UI) — approved design 2026-11-28
Approved look and layout: `docs/mockups/mobile-app.html` (phone) and `docs/mockups/laptop-app.html` (laptop).
The app is for **interacting with the system** (device check, drivers, calibration, trips, post-trip review,
settings, live status), not a glance display while driving. One web page served by the Pi, phone first; at
≥ 820 px the bottom tabs become a left sidebar and history shows list and detail side by side.
Tokens and components: `wakeguard/web/static/ui.css` only (ivory, soft blue, system sans, blue / amber / red).

### What exists today (2026-11-28)
- `wakeguard/web/server.py`: `/` (old dashboard), `/ui.css`, `/api/status`, `/api/stream` (SSE),
  `/api/profiles`, `POST /api/action` with actions mute, unmute, acknowledge, feedback (useful | false_alarm),
  recalibrate, select_profile. Actions are queued in `wakeguard/web/state.Shared` and applied by the camera loop.
- `wakeguard/events/log.py`: one JSONL file per **app run** in `logs/` (`trip_start`, `state`, `event`, `command`,
  `user`, `fault`, `trip_end`). There is no trip concept beyond "one app run", and no driver in `trip_start`.
- Driver profiles: `profiles/<name>.json` (`wakeguard/web/state.Profiles`).

### Decisions (proposed 2026-11-28; adopted as defaults 2026-12-04 when the team lead asked to build; can be overridden)
- D1 (replaced 2026-12-25 by the team lead). **A trip = monitoring.** At power-on the device loads the models, tests
  itself and stands by (blue LED, no alerts). "Bắt đầu chuyến" starts calibration, with L2/L3 on, then monitoring;
  "Kết thúc chuyến" stops all alerts, and is refused while L2/L3 sounds. `--start-trip` / `--no-web` skip the wait.
  A driver who never finished a calibration first gets a dialog that explains it; others go straight to it.
  Before that: a trip **started automatically** when the system reaches MONITORING after calibration, and **ends** on the
  "Kết thúc chuyến" button, on app shutdown, or when the driver changes. A new trip starts at the next calibration.
- D2. The old dashboard page is replaced by the new app at `/` (no legacy page kept).
- D3. Reviews ("Đúng / Sai" per alert) can be given during the trip and after it; the latest answer wins.

### U1. Backend: trips, reviews, device check (READY after D1-D3)
**Why.** History, trip detail and post-trip review need trips as first-class records; today the log only knows
"one app run".
**Files (owned):** `wakeguard/events/log.py`, `wakeguard/events/trips.py` (new: read side), `wakeguard/app.py`
(trip lifecycle), `wakeguard/web/server.py`, `wakeguard/web/state.py`, `tests/test_trips_api.py` (written by the
reviewer before the task starts; read-only for the session).
**Do.**
- Trip lifecycle in the camera loop (single writer of the logs): one JSONL per trip,
  `logs/trip_<YYYYmmdd_HHMMSS>.jsonl`; `trip_start` gains `trip_id` and `driver`; `trip_end` is written when the
  trip ends (D1). Between trips (calibrating, no driver) no trip file is open.
- Alerts of a trip = onsets that reached the driver: `L1:<active arm>`, `L2`, `L3` (silent distraction excluded).
  Each alert gets a stable `alert_id` = its index in the trip.
- Review: `POST /api/trips/<trip_id>/alerts/<alert_id>/review {"value": "correct" | "wrong"}` → queued action;
  the camera loop appends `{"type": "review", "alert_id", "value", "wall"}` to that trip's file (open-append-close
  for a finished trip). Never written from a web thread.
- Read API (parses JSONL, no database):
  - `GET /api/trips` → newest first: `trip_id, start (wall), duration_s, driver, counts {L1, L2, L3}, open`.
  - `GET /api/trips/<trip_id>` → the same plus `alerts [{alert_id, wall, level, detail (e.g. closure 2.4 s),
    review}]`.
  - `POST /api/trip/end` → queued action.
- `GET /api/device` → items `camera, outputs (LED/buzzer driver), ir_lamps, power` with
  `ok | warn | fail | unknown` and a short Vietnamese detail. IR lamps and power are `unknown` until T6 / T3 land:
  report unknown, never a guessed "ok".
- `/api/status` gains `trip_id`, `trip_elapsed_s`, `trip_counts`.
**Acceptance.** `tests/test_trips_api.py` passes (temp `logs/`, synthetic trips; list order, counts, alert ids,
review append, review of a finished trip, unknown device items, 400 on bad ids/values); whole suite + golden replay
pass in the pre-commit hook; `python -m wakeguard.app --video <S04> --seconds 150` produces one trip file with the
L1 alert and `GET /api/trips` lists it.

### C1. Calibration, quality-gated (approved by the team lead 2026-12-04)
**Why.** Today calibration is "the first 30 s, restart if a face is in < 50% of frames": blinks, a glance at the
mirror, a dark cabin or a squint all go into the driver's baseline and the GRU offset. A bad baseline shifts every
later score: too low gives false alarms, too high hides real drowsiness. Face ID's lesson kept here: count only good
frames, show the driver what is wrong, never accept a bad reference silently. Not kept: the pose ring (head range is
not used by any accepted rule yet).

**Rule.**
- A frame is **good** when all gates pass: face found; face large enough (inter-ocular distance ≥ TBD px, measured on
  own sessions); head steady and roughly toward the camera (pose within ±8° of the running median of this calibration,
  and |yaw| < 30°; an absolute "straight" test would fail for any camera mounted off-axis); eyes open (not closed by
  the closure rule with the population baseline); brightness 40-220 (`wakeguard/calibration/quality.py`).
- Calibration completes after **20 s of good frames**, within at most **60 s**. Progress shown = good seconds / 20.
- Baseline (13 raw features) = median over good frames only. GRU: all frames are replayed in order (the GRU needs a
  continuous sequence) but the offset = median of z over **good frames only**.
- Timeout without 20 good seconds: calibration fails with the gate that failed most often, as a Vietnamese message
  ("Thiếu sáng", "Hãy nhìn thẳng", "Không thấy mặt", ...); the driver retries. Never fall back to a bad reference.
- L2/L3 keep running during calibration with population baselines (unchanged).

**Files (owned):** `wakeguard/calibration/session.py` (new: gates, progress, result), `wakeguard/monitor.py`,
`wakeguard/model/gru_alarm.py` (**protected**: offset over a frame mask; its own `safety:` commit for approval),
`wakeguard/config.py` (CALIB_* constants), `tests/test_calibration.py` (written by the reviewer first),
`docs/design/scoring-water-tank.md` or a new `docs/design/calibration.md` (the rule above with measured numbers).
**Shared edges with U1 (they run in parallel):** C1 owns `wakeguard/monitor.py`; U1 owns `wakeguard/app.py`,
`wakeguard/web/*`, `wakeguard/events/*`. `Monitor.step` gains an optional `brightness=None` (None = light gate
passes); C1 may change only that one call in `app.py` to pass `brightness(img)`. U1 copies `calib_gates` and
`calib_failed_reason` into `/api/status` with `getattr(out, name, None)`, so it works before and after C1.
**Status for the app:** `FrameOut` gains `calib_progress`, `calib_gates` (each gate ok / failing now) and
`calib_failed_reason`; U1 exposes them in `/api/status`.
**Acceptance.** Unit tests (blinks and head turns excluded from the baseline; progress only on good frames; timeout
names the main failing gate); replay of the 10 own sessions (`data/raw/VPMT`): share calibrated within 60 s and the
time it takes, reported in the doc; golden fixtures regenerated in a separate commit (calibration now ends at a
different time) with the before/after difference explained.

### U2. Frontend shell + Trang chủ + Lịch sử + Chi tiết chuyến (after U1)
**Files (owned):** `wakeguard/web/app.html`, `wakeguard/web/static/app.js`, `wakeguard/web/static/app.css`
(page-specific only; tokens stay in `ui.css`), `wakeguard/web/server.py` (serve them at `/`),
`tests/test_web_app.py` (serving and no external URLs).
**Do.** Single page, hash routes `#/home`, `#/history`, `#/trip/<id>`; vanilla JS, no CDN, no build step (the Pi
is offline). Home: live status card from `/api/stream`, trip counts, "Kết thúc chuyến", "Tắt tiếng cảnh báo nhẹ",
alerts of the current trip with Đúng / Sai; on laptop the 10-minute score chart as in the mockup. History: trips
with amber (L1) and red (L2+L3) counts. Trip detail: alerts with Đúng / Sai and "đã đánh giá". "Mất kết nối" banner
when the stream stops. Bottom tabs < 820 px, sidebar ≥ 820 px.
**Acceptance.** Screenshots at 390×844 and 1280×800 of each screen, light and dark, sent to the team lead next to
the mockups; any visible difference from the mockup is listed. No text pair below 4.5:1.

### U3. Frontend: Tài xế, Hiệu chuẩn, Cài đặt, Kiểm tra thiết bị (after U2)
**Files (owned):** `wakeguard/web/static/app.js`, `wakeguard/web/static/app.css`, `wakeguard/web/app.html`,
`wakeguard/web/state.py` (settings persistence), `tests/test_settings_api.py`.
**Do.** Drivers: list, create, select (selecting recalibrates, existing action). Calibration: progress ring from
`calib_progress` and "thấy mặt"; the gate list of the mockup appears only when T7 provides gates (until then show
progress and face only). Settings: "Tắt tiếng cảnh báo nhẹ" (persisted default, mutes L1 beeps only), dark at night
(client side), device health link; the lock note that microsleep alerts always sound and thresholds cannot be
changed. Device check: `/api/device` items. No volume setting (active buzzer).
**Acceptance.** As U2 (screenshots vs mockup), plus `tests/test_settings_api.py`.

## 2. Not for coding sessions
- Review of the 10 existing commits with the team lead (one per sitting, explained, kept / changed / dropped).
- Merging `refactor/layout` into `main` and pushing: team lead only.
- Thesis text, benchmark table with other models (teammates).
