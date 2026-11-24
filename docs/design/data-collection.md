---
status: draft
spec_version: 1.0-draft
last-reviewed: 2026-10-29
replaces: docs/DATA_COLLECTION.md (after review)
---
# Data collection spec (drowsiness)

Contract between the collection tool (team lead) and the model work (AI member).
If the data does not match this spec, the data is wrong, not the spec.
Values marked **TBD (bench)** are decided by the Pi benchmark (step 0) before the tool is written.

## 1. Scope
- Target: **drowsiness only**. Distraction (looking away, phone) and head turns are out of scope.
- Collected **on the Raspberry Pi 4 with the OV5647 + IR lamps**, the same hardware as runtime.
- The file stores **raw face-pipeline output only** (MediaPipe's models, run by `wakeguard/vision/face_onnx.py`, the
  same code the runtime uses). Feature engineering, normalization, windowing and train/test splits belong to
  the model work and are out of scope here.

## 2. Why the old data is replaced
`data/raw/*.csv` (60 normalized features + binary label) has no time, no subject, drops no-face frames,
and stores only normalized points. It cannot support a GRU window or leave-one-person-out.
It is kept as legacy and is not compatible with this spec.

## 3. Capture contract
Implemented once in a shared module (`wakeguard/vision/capture.py`). The tool uses it now; the product app (`wakeguard/app.py`) will
migrate to it later (option B). No capture code is duplicated inside the tool.

| Item | Value |
|---|---|
| Camera module | OV5647, 3.6 mm lens, 67° FOV, sold as "night vision". Sees IR (Face ID flood light visible in a dark room, 2026-10-26) → no IR-cut filter in front of the sensor. Indoor office light gives a pink cast (user, 2026-10-29) → no auto IR-cut either: `ir_filter=none` |
| Runtime environment | Native on the Pi (no Docker): `~/wakeguard/.venv312` (Python 3.12, uv) with `onnxruntime`, `opencv-python-headless`, `numpy`, `flask`. Runs as the user unit `collector.service` (enabled, linger on), port 8000 |
| Camera backend | `rpicam-vid` subprocess streaming I420 (`RpicamSource`); no Python camera bindings needed. If the camera process exits, the tool retries every 5 s and a running session ends with `end_reason="camera lost"`. `cv2.VideoCapture` only for development on a laptop webcam |
| Sensor mode | **1296x972** (2x2 binned, ISP scales to 640x480; same 30 fps camera and same face-pipeline cost). Chosen 2026-10-27: visibly sharper after focusing, and binning gives better SNR / less aliasing than the 640x480 skipped mode. The one bench run of 1296 was invalid (subject did not close the eyes), so a numeric A/B is still owed |
| ISP noise reduction / tuning | TBD (bench): default vs `HighQuality`; `ov5647.json` vs `ov5647_noir.json` |
| Resolution | 640 x 480 |
| Horizontal flip | **No** (mirroring is for preview display only) |
| Color mode fed to the face pipeline | **`gray3`** (gray replicated to 3 channels), chosen 2026-10-31 so day and night IR images look alike; recheck under night IR. Compared with `rgb` and `gray3_clahe`. 1-channel `GRAY8` is rejected by Face Landmarker (verified). Webcam A/B, 1 subject, 1943 frames, ONNX pipeline (2026-10-31): open/closed d' EAR 3.40 / 3.35 / 3.30, face found 100 / 100 / 98.9-100%, eye jitter 0.20 / 0.15 / 0.16 px, so gray does not hurt on a normal camera and CLAHE adds nothing. eyeBlink open baseline shifts (0.19 vs 0.22), so modes must not be mixed. NoIR clip on the Pi camera, indoor cafe light, 1 subject, 2330 frames (2026-10-31): d' EAR 8.04 / 8.32 / 7.93, d' jawOpen 3.48 / 3.89 / 3.78, face found 100% in all modes and phases, eye jitter 0.53 / 0.58 / 0.55 px. Night IR not measured yet |
| Face pipeline | `wakeguard/vision/face_onnx.py` on **onnxruntime** (no `mediapipe` import). Models: the three networks of `face_landmarker.task` (BlazeFace 128, FaceMesh-V2 256 → 478 points, blendshapes 146→52) converted to ONNX by `lab/datasets/convert_face_models.py`; each matches its TFLite original to ≤ 3e-4. Chosen 2026-10-29 so the training data comes from the exact runtime pipeline |
| Tracking | One face. ROI from the previous frame's landmarks (MediaPipe's recipe: box ×1.5, square, eye line 33→263 level); BlazeFace only when there is no face or presence < 0.5 (then re-detected on the same frame). **No landmark smoothing** (MediaPipe VIDEO mode applies a One-Euro filter) |
| Head pose | MediaPipe's geometry pipeline re-implemented (63° vertical-FOV camera, weighted Procrustes on the canonical face, cm) |
| Parity with MediaPipe 0.10.18 (Pi, 2026-10-29) | Fresh detection on the same image: landmarks 0.00% IOD, blendshapes max 0.001, pose 0.0°. 90-frame synthetic motion (tracking): landmarks median 0.64% IOD (p95 1.21%), blendshapes mean 0.004 (max 0.10), pose median 0.41° (max 1.5°). The tracking gap is attributed to MediaPipe's smoothing and ROI details (not isolated). MediaPipe stays available as `--face-backend mediapipe` for comparison only |
| Speed (Pi 4, face in frame) | 61 ms/frame median (~16 fps): mesh 52, blendshapes 6.6, pose 2.6 ms; BlazeFace 9.7 ms when it runs. onnxruntime intra-op spinning must stay **off** (on: 102 ms) |
| Target FPS | TBD (bench); actual FPS is whatever the loop achieves and is recorded per frame via `t_ms` |

## 4. Files and naming
```
data/sessions/<subject_id>/<session_id>.csv
data/sessions/<subject_id>/<session_id>.meta.json
data/sessions/<subject_id>/<session_id>.mp4        # when the session records video
```
- `subject_id`: `S01`, `S02`, ... Anonymous. The name-to-ID mapping is kept offline by the team lead, never in the repo.
- `session_id`: `<subject_id>_<YYYYMMDD-HHMMSS>`, e.g. `S03_20261102-201530`. Wall time comes from the browser at session creation, because the Pi has no RTC and no NTP on its own AP (seen ~2 days behind). `t_ms` is monotonic and unaffected.
- While recording, the CSV is `<session_id>.csv.partial`, flushed every ~1 s, and renamed to `.csv` on normal end.
  An aborted session keeps `.partial` and its last row has `marker=abort`.
- The tool **refuses to start** if the target file already exists. Files are never overwritten.
- `data/` is git-ignored. Data is shared outside git.

## 5. CSV format
- UTF-8, comma separator, `.` decimal, one header row, **one row per camera frame**.
- Rows are written from session start to session end, **including frames with no face** and pauses.
- Missing value = empty field.

### 5.1 Columns (in this order, 1513 total)

| # | Column(s) | Type | Meaning |
|---|---|---|---|
| 1 | `frame_idx` | int | 0, 1, 2, ... over the whole session |
| 2 | `sec` | int | `floor(t_ms / 1000)` |
| 3 | `frame_in_sec` | int | 0-based index of the frame within its `sec` |
| 4 | `t_ms` | int | Monotonic ms since session start, taken **when the frame is grabbed** (before inference) |
| 5 | `face_found` | 0/1 | The face pipeline returned a face (presence ≥ 0.5) |
| 6–1439 | `lm000_x, lm000_y, lm000_z, ..., lm477_z` | float, 5 dp | All 478 landmarks in MediaPipe's coordinates (x, y normalized to image size, z relative depth on the x scale). Empty if `face_found=0` |
| 1440–1491 | `bs__neutral, bs_browDownLeft, ..., bs_noseSneerRight` | float, 4 dp | 52 blendshape scores in MediaPipe's output order (`bs_` + category name), from the blendshape model. Empty if `face_found=0` |
| 1492–1507 | `tf_r0c0, tf_r0c1, ..., tf_r3c3` | float, 4 dp | 4x4 head pose (canonical face → camera, cm, MediaPipe axes: y up, z towards the viewer), row-major. Empty if `face_found=0` |
| 1508 | `stage` | str | Script stage id (section 7), `idle` when not in a stage |
| 1509 | `label` | str | Ground-truth state (section 6) |
| 1510 | `label_src` | str | `script` (set by the stage) or `operator` (set live by the operator) |
| 1511 | `marker` | str | Usually empty. `stage_start`, `stage_end`, `cue`, `mark`, `abort` |
| 1512 | `proc_ms` | float, 1 dp | Color conversion + face pipeline for this frame, ms |
| 1513 | `brightness` | float, 1 dp | Mean gray level of the frame, 0–255 |

Notes for the AI member:
- Frame spacing is **not constant**. Build windows on `t_ms` (seconds), not on frame counts.
- Landmark indices are MediaPipe's canonical 478 indices (468 face + 10 iris). The old 20 points are a subset.
- Do not use rows with `label=unlabeled` for training.

## 6. Labels
One label per frame. Multi-class at collection; the model work maps classes to its own target (e.g. binary).

| Label | Group | Definition (what the subject does) |
|---|---|---|
| `normal` | awake | Facing the road, eyes open, natural blinking. Single blinks stay `normal` |
| `talking` | awake (hard negative) | Talking, smiling, laughing |
| `eyes_half` | drowsy | Eyelids drooping, about half closed, blank stare |
| `eyes_closed` | drowsy | Eyes fully closed, head roughly straight |
| `yawn` | drowsy | Mouth wide open in a yawn, with or without a hand covering |
| `nodding` | drowsy | Head dropping forward with eyes closed or half closed, including the jerk back up |
| `unlabeled` | — | Pauses, setup, anything not covered above. Excluded from training |

Labels are acted, so boundaries are approximate (~0.5 s). The model work may drop frames within ±0.5 s of a label change.

## 7. Collection modes and script
Both modes are supported; the mode is recorded in `meta.json`.

- **Solo**: the subject alone. Only the script drives labels (`label_src=script`). Cues come from the Pi buzzer,
  because the subject cannot see a screen with eyes closed.
- **Operator**: a second person runs the web UI. Same script, plus live label override
  (`label_src=operator`). The label change takes effect at the Pi-side `t_ms` when the command arrives.

Buzzer cues: 1 short beep = switch to the next action, 2 short beeps = stage end, 1 long beep = session end.
The browser also speaks the short action name in Vietnamese (full sentence stays on screen, because a long sentence delays the action on 4–5 s steps) when the device has a Vietnamese voice; the buzzer stays the cue that always works.

### 7.1 Script `v3` (durations are a proposal, to be tuned after the first pilot session)

| Stage | Content | Labels | Duration |
|---|---|---|---|
| `S1_baseline` | Look at the road, blink naturally | `normal` | 30 s |
| `S2_talking` | Three spoken prompts, 10 s each, eyes on the road: what you ate today, the way to work, a funny story with laughter. Prompts rather than a text to read, because reading pulls the gaze down | `talking` | 30 s |
| `S3_drift` | 2 x [(normal 5 s → eyes_half 10 s → eyes_closed 2.5 s) then (normal 5 s → eyes_half 10 s → slow head drop 4 s → jerk awake, normal 5 s)]: four rounds, two end in closed eyes, two in a head drop | per cue | 83 s |
| `S4_yawn` | 3 x (yawn 3 s → normal 5 s → yawn with hand over mouth 5 s → normal 5 s) | per cue | 54 s |

197 s of recording + 3 rests of 10 s = about 3 min 47 s, solo and operator alike. Seconds per label: normal 90, talking 30, eyes_half 40, eyes_closed 5, nodding 8, yawn 24. Eye closures stay short on purpose: a driver nodding off closes the eyes for a few seconds, and a sustained closure is separable from `eyeBlink` by a rule (d' ~7 on the NoIR camera). The 2.5 s step allows ~1 s to react. Head turns are not collected: the head-pose rule handles them at runtime (decided 2026-10-31).

### 7.2 Sessions per subject
- Minimum: 1 session in daylight + 1 session at night with IR.
- Subjects who wear glasses: one extra session with glasses.
- Target number of subjects: ≥ 10 (a planning number, not statistically derived). Leave-one-person-out makes subject count matter more than frame count.

## 8. `meta.json`
```json
{
  "spec_version": "1.0-draft",
  "tool_commit": "<git short hash>",
  "subject_id": "S03",
  "session_id": "S03_20261102-201530",
  "mode": "solo | operator",
  "operator_id": "S01 | null",
  "script_id": "v3",
  "start_time": "2026-11-02T20:15:30+07:00",
  "clock": {"source": "browser | pi", "pi_offset_s": 0.0},
  "consent": true,
  "camera": {"sensor": "ov5647", "lens_fov_deg": 67, "ir_filter": "none | fixed | auto", "focus_distance_cm": null,
             "backend": "...", "width": 640, "height": 480, "flip": false, "color_mode": "..."},
  "face_pipeline": {"backend": "onnxruntime", "version": "...", "running_mode": "tracking",
                    "source_task_sha256": "...", "models": {"face_detector": "<sha256>", "...": "..."},
                    "presence_threshold": 0.5, "detection_threshold": 0.5, "smoothing": "none", "pose": "..."},
  "environment": {
    "location": "car | indoor",
    "lighting": "day | dusk | night_ir | indoor",
    "ir_lamps": true,
    "camera_position": "dashboard | visor | other"
  },
  "subject": {"glasses": "none | clear | sun"},
  "kss_before": null,
  "kss_after": null,
  "video_saved": true,
  "video_consent": true,
  "video": {"file": "S03_20261102-201530.mp4", "ok": true, "frames": 0, "frames_encoded": 0, "fps": 14.2, "dropped_frame_idx": [], "encoder": "h264_v4l2m2m", "bitrate": "1500k", "color": "camera rgb, not flipped"},
  "notes": "",
  "completed": true,
  "end_reason": "script completed | finished early by operator | aborted by operator | camera lost | internal error | app stopped",
  "precheck": {"Thấy mặt": "100%", "Độ sáng": "77", "FPS": "16.0", "Nguồn": "ổn"},
  "power": {"throttled_start": "0x0", "throttled_end": "0x0", "undervolt_s": 0.0, "throttled_s": 0.0, "temp_max_c": 58.4},
  "stats": {
    "frames": 0, "duration_s": 0.0, "fps_mean": 0.0, "fps_min_1s": 0,
    "face_found_ratio": 0.0, "seconds_per_label": {}
  }
}
```
- `environment.lighting`, `environment.location` and `environment.camera_position` are preset in the form (indoor, indoor, dashboard), then keep the last values used. Whoever collects must change them when the setup differs: the tool cannot detect a wrong value.
- Both consent boxes are ticked by default. The collector asks each person before starting; `consent=true` in meta.json records that.
- `video.ok=false` means the 1:1 link between video frames and CSV rows is broken (`frames_encoded` differs from `frames`). The Pi hardware encoder drops frames on incompressible noise (61 of 153) but kept every frame on camera and moving-image tests (157/157, 153/153).
- `kss_before` / `kss_after`: optional Karolinska Sleepiness Scale self-report (1–9).
- `power` comes from `vcgencmd`, polled every 2 s during the session; `undervolt_s` > 0 means the session ran on a sagging supply and should be reviewed.
- `stats`, `completed`, `end_reason`, `power` are written by the tool at session end. `completed` is true only for `script completed`.

## 9. Quality gates
**Pre-check (10 s, before the tool allows start):** face found ≥ 95% of frames, brightness within 40–220,
FPS ≥ 10, and on the Pi no under-voltage at that moment. Failing any check shows a warning and blocks start.
Since 2026-11-24 the window checks live in `wakeguard/calibration/quality.py` (thresholds in `wakeguard/config.py`
QUALITY_*), shared with the product's calibration so recorded data and live use pass the same bar; the collector
adds the power check. Same results as before (`tests/test_quality.py`). The page's look comes from the shared UI kit
`wakeguard/web/static/ui.css`, served at `/ui.css`; computed styles of every element are identical to before in 4
states, light and dark.

**`validate_session.py` (run on a laptop before handing data over):**
- Header matches section 5.1 exactly; 1513 columns.
- `frame_idx` contiguous from 0; `t_ms` strictly increasing; `sec`/`frame_in_sec` consistent with `t_ms`.
- `face_found=0` ⇔ landmark, blendshape and matrix fields empty.
- `label` ∈ section 6 set; `label_src` ∈ {`script`, `operator`}.
- Reports: duration, FPS mean/min, longest gap between frames, face_found ratio, seconds per label.

## 10. Size
~11–12 KB per row (estimate, not measured). At 15 FPS, a 10-minute session is ~100 MB; gzip is allowed for storage/transfer.

## 11. Privacy
- The CSV contains no images, but landmarks are biometric data. Written consent from every subject; `consent=true` is required to start.
- Video is real face footage (640×480, H.264, camera color, not flipped), on by default with its own consent box, 1 frame per CSV row. It lets the team check labels and re-run the pipeline. Never committed, deleted when the thesis ends.
- After a session the page offers the files to the phone or laptop of whoever collected it (zip, or video / CSV / meta alone); they stay on the Pi until the collector deletes them. Delete unlocks only after the whole zip was sent, and needs a confirmation. `subjects.json` is kept so a person keeps the same id. Downloads and deletes are served only to clients on the Pi's own AP.

## 12. Open items
| Item | Decided by |
|---|---|
| Sensor mode, color mode, denoise/tuning | Pi benchmark (step 0), after the lens is focused |
| Target FPS vs the < 50 ms budget (face pipeline is ~61 ms/frame on the Pi 4, the 478-point mesh alone 52 ms) | Team decision; options: INT8 mesh (must be decided **before** mass collection, it changes the data), threading, overclock |
| Stage durations in script v1 | First pilot session |
| Pre-check thresholds (95%, 40–220) | First pilot session |
