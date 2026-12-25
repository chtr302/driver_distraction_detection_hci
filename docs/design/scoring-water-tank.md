---
status: draft
last-reviewed: 2026-11-23
---
# Scoring and alert levels

## Current implementation (2026-11-23)
The layered rule below is implemented in `wakeguard/rules/` (closure, drowsiness, microsleep, distraction, health,
arbiter), driven by `wakeguard/monitor.py` and `wakeguard/state_machine.py`; parameters in `wakeguard/config.py`
("ALERT RULES"); live app `python -m wakeguard.app`. Status: team lead agreed the direction on 2026-11-23
("đúng"); exact beep patterns still open (week 2).
The old water tank (`lab/baselines/mlp/water_tank.py`: MAX_SCORE 150, LV1 50, LV2 100, +5 / -2) is kept only for the
old MLP baseline and the webcam demo; the product no longer uses it.

## Alert outputs (decided 2026-11-06)
| Level | Score | LED | Buzzer (`lab/baselines/mlp/feedback.py`) | Mute |
|---|---|---|---|---|
| 0 safe | < 50 | green | silent | n/a |
| 1 warning | 50–99 | yellow | one 0.15 s beep every 2 s | silences the buzzer |
| 2 critical | ≥ 100 | red | 0.25 s on / 0.15 s off, continuous | **ignored**: always sounds |

No vibration unit (dropped 2026-11-06). The buzzer is the only cue that reaches a driver with closed eyes, so the
critical level cannot be muted (safety thresholds are never disabled).

## Why the tank has to change (measured 2026-11-23)
Out-of-fold scores of the final model (arm C, 3-seed ensemble, alpha 0.12, delta 2.0), 1184 awake sessions,
12.3 awake hours (NTHU framed, NTHU-18 nonsleepy, SUST notdrowsy, UTA alert). Scripts: `lab/eval/alert_eval/`
(run from the repo root with `python3 lab/eval/alert_eval/<name>.py`; dev machine only, no training).
- Today: **5.67 false yellows/h and 4.95 false reds/h** (`spam.py`, `adapt.py`). Red cannot be muted.
- The tank counts frames: 0→50 takes 0.83 s and 50→100 another 0.83 s, so yellow and red are almost the same
  event.
- False warnings come in bursts: 67% start within 60 s of the previous false warning (`spam.py`).
- A blink alone does not cross the threshold: on awake frames it raises the smoothed score by 0.23 (median),
  1.18 (p99), while awake frames sit at -2.10 (median) against a threshold of +2.0. Before a false warning the
  score had already been near the threshold (median +0.97 over the previous 10 s, 49% of that time within 1 logit);
  45% of false warnings have a blink in the 2 s before. So the blink is the last push on a score that has drifted
  (posture, squint, light different from calibration) (`mech.py`).
- Patching the tank helps but does not reach a usable rate: a 30 s refractory after each yellow gives 4.22/h, plus a
  slow, clamped offset adaptation 3.49/h, sensitivity unchanged (`adapt.py`).

## What the references ask for
- **Euro NCAP Safe Driving – Driver Engagement protocol v1.1 (Oct 2025)**, sections 1.3–1.4:
  - drowsiness = KSS above 7 at the latest (or an equivalent metric); up to 10 min learning period per journey is
    allowed for impairment states;
  - microsleep = eye closure of 1–2 s (the maker declares the value inside this range); sleep = continued closure
    ≥ 3 s; unresponsive = eyes closed ≥ 6 s;
  - microsleep and sleep warnings must be distinct from, and more urgent than, the drowsiness warning;
  - a degraded or non-functional monitor (e.g. face not visible) must tell the driver within 10 s; the audible part
    may be given only once per journey, the visual one stays;
  - detection sensitivity must not be manually adjustable.
- **Euro NCAP Technical Bulletin SD-201 v1.1 (Oct 2025)**, indicative values (not pass criteria):

  | State | False alerts / h | True positive rate |
  |---|---|---|
  | Drowsiness | 0.5 | 40% |
  | Microsleep | 0.01 | 40% |
  | Sleep | 0.005 | 40% |
  | Unresponsive | 0.001 | 60% |
- **Commission Delegated Regulation (EU) 2021/1341**: warn at KSS ≥ 8 (may warn at 7); mean sensitivity over
  participants above 40%; the warning "may cascade and intensify until acknowledgement", and an improvement of the
  measured behaviour counts as acknowledgement.

Today's rule is about 11× over the drowsiness budget, and its red is about 500× over the microsleep budget.
The main design error: the "drowsiness" warning is a one-second event, while the references treat drowsiness as a
state over minutes and keep short eye closures as a separate, more urgent level.

## Layered rule (proposed 2026-11-23, implemented in `wakeguard/rules/`)
Three layers, each with its own job:

| Layer | Trigger | Output | Mute |
|---|---|---|---|
| **L1 drowsiness** (state) | share of face frames in the last 120 s with EMA(z) > 2.0 is ≥ 30%; at least half the window has a face; then 5 min refractory | yellow LED + 3 short beeps once; message "Bạn đang buồn ngủ, hãy nghỉ" stays on screen until acknowledged or 5 min | beep only |
| **L2 microsleep** | eyes closed continuously ≥ 2.0 s | red LED, 0.25 s on / 0.15 s off until the eyes are open again for 1 s | **no** |
| **L3 sleep** | eyes closed continuously ≥ 3.0 s (≥ 6 s: same, plus message "không phản hồi") | red LED, continuous tone until the eyes are open again for 2 s | **no** |
| **Distraction** (added 2026-11-23; **experimental: logged, silent**, `DISTRACTION_ALERTS = False`) | head turned > 25 deg (yaw) or down > 20 deg (pitch) from the calibration pose, 3 s accumulated (on-road gaps < 0.5 s ignored; face lost right after looking away counts, for up to 10 s; then "no face" takes over) | yellow LED, repeating "distraction" pattern until back on the road 1 s | **no** (proposal: 3 s away at 60 km/h is 50 m blind) |
| **Standby** (2026-12-25) | no trip is running: before "Bắt đầu chuyến" and after "Kết thúc chuyến" | blue LED, message "Chưa giám sát"; **no rule runs**, only faults are reported. One beep when a driver has been in view for 60 s (`START_REMIND_S`) without starting; again only after the seat was empty for 10 s. Ending a trip is refused while L2/L3 sounds. Known risk: a driver who ignores the beep gets no alerts | n/a |
| **No face** | no face for > 10 s (also before calibration ends) | blue LED, screen message; one beep at onset, at most once every 5 min; state DEGRADED | n/a |
| **Fault** | camera delivers no frame for 2 s; or the camera loop itself hangs for 5 s (`LOOP_STALL_S`, watched by the buzzer thread) | white LED, message "hệ thống KHÔNG giám sát được"; one beep for each new fault, at most every 5 min (since 2026-12-25; before: once per program run); state FAULT. LED or buzzer failing the self-test: also FAULT, until the program is restarted | n/a |

Priority when several hold (`arbiter.py`): L3 > L2 > fault > standby > distraction > no face > L1 > yawn > degraded > calibrating
> ok. "No face" is above L1 since 2026-12-25: an L1 message (up to 5 min) used to hide that nobody was being watched.
**L3 in a camera stall** (2026-12-25, team lead): an L3 that is sounding when the frames stop goes on for up to 30 s
(`L3_STALL_HOLD_S`, chosen, not measured), then the fault takes over. An L2 is not held: it becomes the fault after 2 s.
Slow processing (< 8 fps over 5 s) also gives DEGRADED. L2/L3 hold their alert while it is active: a second closure
run before the eyes have been open 1 s (2 s for L3) continues the same alert instead of starting a new one.

**Where three settings come from** (moved here from code comments, 2026-12-25):
- *Eyes used before calibration ends* (`POP_BASE_BLINK`, `POP_BASE_EAR`): median calibration baseline of 2,484
  public-data sessions (2026-11-23).
- *Head turned away*, 3 s: measured 2026-11-23 on NTHU-18 `head_aside` labels, chosen on the same data: 0.78 false/h on
  awake data, 42% of the runs of 3 s or more reached. Measured with the wrong pitch sign (see below).
- *Yawn*, jawOpen 0.4 for 1.0 s: chosen 2026-12-21 on own data (10 sessions, 9 people, 60 acted yawns, 4 min of talking;
  labels lag the script, so a yawn counts within 5 s after its label): 18 of 60 yawns caught, 1 count in all the
  talking, 0 in normal driving and eye/nod segments. Acted yawns are short; real ones are longer.

**Corrections of 2026-12-25** (code review):
- *Short face loss.* A face lost for up to 0.5 s (`closure.FACE_GAP_S`, chosen, not tuned) pauses the closure count; one
  lost frame used to put it back to 0. Nothing fires during the pause. On 10 own sessions and 2 Pi takes (0.75 h) the
  L2/L3 onsets are identical to before. With 5% of the frames dropped at random (Pi takes, 40 draws) L3 onsets per take go
  from 0.75 to 3.48 of 3.5. The false rates below were measured with the old count and not repeated: the public
  datasets are not on the dev machine.
- *Time without frames* (over 2 s) does not count as closed: a blink on the first frame after a stall used to be an L3.
- *Looking down.* Pitch goes UP when the head goes down; the distraction rule tested the opposite sign, so it caught
  looking up. Fixed. The pitch part of every distraction rate in this file was measured with the wrong sign and is out
  of date (yaw caused 47 of the 55 SUST onsets, pitch 1). On the Pi takes the fixed rule catches looking at the
  laptop at the end of both; the 14 deg glance at the mute button stays below 20 deg.

Rules shared by all layers:
- Eyes closed = both `eyeBlink` > the driver's calibration baseline + 0.3 **and** both EARs < 0.7 × baseline EAR.
  Relative to the driver, not an absolute value, because the absolute `eyeBlink` depends on the camera (own sessions
  sit at 0.43 with the eyes open).
- L2/L3 run from the first frame, during calibration too, with population baselines until calibration ends. Euro
  NCAP has no learning period for microsleep/sleep, and today's 30 s calibration is a blind spot.
- Calibration is refused and starts again (2026-12-25) when more than 35% of its face frames are closed against the
  driver's own most open eyes since calibration began (`CALIB_MAX_CLOSED`), or when frames stopped for over 2 s.
  Why: closed eyes taken as the baseline switched L2/L3 off for the whole trip. Compared with the driver, not with the
  population: one of 9 own drivers reads 97% closed while awake against the population. Measured on 20 awake 30 s
  windows (10 sessions, overlapping): highest 21%, all accepted. Not caught: eyes closed for nearly the whole first
  window, because no open eyes were seen.
- Looking down during calibration (2026-12-25): when the baseline `eyeBlink` of either eye is above 0.5
  (`CALIB_MAX_BASE_BLINK`), the lids were half down and closed eyes can no longer be told apart (own recordings S06,
  S11, S12, checked on video). The app says "Nhìn thẳng ra đường, đừng nhìn màn hình" and calibrates again, at most
  twice; then it accepts the baseline and shows "Nhận diện nhắm mắt có thể kém" for the whole trip (`closure_weak` in
  the log). 5 of 10 own sessions would be asked; the two Pi takes of 2026-12-06 (at most 0.20) would not.
- A change of driver clears the L1 windows, the 5 min refractory and the L1 message (2026-12-25); L2/L3 stay.
- Timings are in seconds, not frames, so a slower Pi keeps the same behaviour.
- RL (`feedback-learning.md`) may move only the L1 parameters, inside bounds already measured below:
  delta in [2.0, 3.0], share in [0.1, 0.5], window in {60, 120} s. It never changes L2, L3 or the no-face rule.
- L1's display level for the dashboard is the 120 s share (0–100%) with its threshold, instead of the tank.

### Alerts in the trip log (2026-12-04)
A trip's alerts are the onsets that reached the driver: L1 of the active arm, L2, L3. The other L1 arms and the
silent distraction rule are logged (`wakeguard/events/log.py`) but are not alerts. L2/L3 also record how long the
eye closure lasted. The driver may answer "correct" / "wrong" per alert, during or after the trip (`review`
records); since 2026-12-05 an answer about an L1 alert also updates the driver's bandit (`feedback-learning.md`
"Runtime (T8)"), and nothing else adapts from them. When a trip starts and ends, and the web API:
`docs/ARCHITECTURE.md`.

### Measured (`ncap.py`, `final.py`; out-of-fold, same awake hours)
TPR = share of sequences reaching the layer: NTHU-18 sleepy/slowBlink sequences, and UTA drowsy videos
(self-reported, about 10 min each; the closest match to the KSS-based definitions).

| Rule | False alerts | False / h | NTHU-18 sleepy | UTA drowsy |
|---|---|---|---|---|
| Today, yellow (tank 50) | 70 | 5.67 | 0.86 | not measured |
| Today, red (tank 100) | 61 | 4.95 | 0.85 | not measured |
| L1 (120 s, 2.0, 30%) | 6 | 0.49 | 0.60 | 0.21 |
| L1, leave-one-fold-out | 12 | 0.97 | 0.59 | 0.19 |
| L2 (closure ≥ 2.0 s) | 2 | 0.16 | 0.51 | 0.38 |
| L3 (closure ≥ 3.0 s) | 0 | 0.00 | 0.32 | 0.28 |
| **L1 or L2** | **8** | **0.65** | **0.71** | **0.43** |

- The L1 row was chosen on the same data; the leave-one-fold-out row (choose on 5 folds, score the 6th) is the
  honest estimate: about 1 false drowsiness alert per hour, and the chosen setting moves between folds.
- Closure threshold choices (`ncap.py`): absolute `eyeBlink` > 0.5 gives 1.06/h at 1.5 s; the relative rule above
  gives 0.49/h at 1.5 s and 0.16/h at 2.0 s. A stricter relative rule (+0.5, 0.5×) drops to 0.08/h but reaches only
  13–21% of drowsy sequences.

### Runtime check (2026-11-23, `python lab/eval/replay.py`)
The runtime rules replayed on the same out-of-fold scores, frame by frame:
- L1 arm A2: onsets identical to the reference `ncap.py l1()` in all 2,370 sessions; 0.49/h, 0.60 / 0.21.
- L2 / L3: 63 sessions differ, all by the runtime holding the alert (fewer onsets, never extra); pooled rates
  unchanged: L2 0.16/h, L3 0.00/h, L1 + L2 0.65/h, 0.71 / 0.43.
- L1 arms: A1 0.89/h, A2 0.49/h, A3 0.41/h, A4 0.08/h (reach as in the RL table, `feedback-learning.md`).
- Distraction, false onsets on awake data with head_aside frames excluded: UTA alert 0.76/h, NTHU-18 nonsleepy 0/h,
  but **SUST (real cars) 19.2/h** and NTHU framed 12.9/h (0.16 h only). In real driving the head turns for mirrors
  and junctions; the rule is not usable in a car as is. Open: higher yaw threshold, speed gating, or eye gaze.
- End to end on a recorded own session (S04, `wakeguard.monitor.Monitor` on the video): calibration ends at 30 s,
  EMA identical to `lab/eval/run_video.py` (max difference 5e-5 over 2,424 frames), L1 fires at 117.6 s,
  8.6 ms per frame median on the dev Mac including the face model.

### Limits of these numbers
- 12.3 awake hours resolve about 0.08/h (one event). The microsleep and sleep budgets (0.01 and 0.005/h) cannot be
  checked without more than 100 h of awake driving.
- No recording is longer than about 10 min; L1's 5 min refractory and long-drive behaviour are untested.
- SUST (real car) clips are 10 s each, too short for a 120 s window, so SUST is not in the L1 TPR.
- All sources are IR or daylight datasets; the Mac webcam and the Pi camera in the car are not measured.
- The UTA drowsy TPR (0.43 combined) is close to the 40% indicative value; NTHU-18 is above it.

## Distraction: decision of 2026-11-23
Analysis of the 55 SUST onsets (1,033 not-drowsy clips, 2.87 h): 47 triggered by yaw, 1 by pitch, 15 involve the
face lost after turning; max |yaw| median 44 deg; 4 people give 37 of 55. SUST has no "eyes on road" label, so
19/h is an upper bound of the false rate, not the false rate.
Decision (team lead): option E now, the rule runs and is logged (`FrameOut.distracted`, onset "distraction") but
never drives the LED/buzzer; then option C (eye gaze from the `eyeLook*` blendshapes, which the processed CSVs
already hold) evaluated offline. In-car recordings (week 3) must add an "eyes on road / off road" label.
Rejected for now: higher thresholds only (35 deg / 25 deg reaches 1% of NTHU-18 head_aside runs), speed gating
(no speed signal in the hardware).

### Option C measured (2026-11-23, `python lab/eval/gaze_eval.py`)
Gaze from the `eyeLook*` blendshapes, relative to calibration, added to head pose (head + k x gaze) or used as a gate
(head away and eyes not turned back toward the road). Same data, same 3 s / 0.5 s rule:
- Blendshape gaze is noisy: |h| p90 0.40 on head_normal awake frames vs 0.59 on head_aside; corr(yaw, h) +0.23.
- No variant beats head pose alone. Head only, yaw 25: UTA 0.76/h, SUST 20.9 onsets/h, head_aside recall 0.42;
  yaw 30: 0.25/h, 14.6/h, 0.30. Gaze variants sit on the same trade-off: k +20 gives recall 0.50 but SUST 22.7/h and
  UTA 3.9/h; the gate 0.1 gives SUST 15.7/h at recall 0.28 (no better than yaw 30).
- Conclusion: blendshape gaze adds no information here. Not tried: gaze from the iris landmarks (468-477, present in
  the processed CSVs but not in the cache). Distraction stays silent (option E).

### Distraction: what the references say (research 2026-11-24)
- **Reference rate.** Mulhall et al., *Human Factors* 66(9), 2023 (DOI 10.1177/00187208231194543): 20 drivers,
  168.8 h of naturalistic driving with an automotive DSM. Euro NCAP long glances away (>= 3 s): **0.89 events/h**
  (per driver 0.07-4.55/h); VATS 0.21/h. Kuo et al., DDI 2024, trucks (~31,000 h): 0.96/h. So even a perfect
  detector alerts about once an hour; our head rule's 19/h on SUST is ~20x that, most of it is rule noise.
- **Euro NCAP Driver Engagement v1.1, 1.2.1-1.2.2; SD-202 v1.2.** Long distraction = one gaze away 3-4 s (declared
  by the maker). Gaze locations include **driving tasks too: rear-view and side mirrors, instrument cluster**; the
  maker may use other inputs to judge whether a glance fits the situation, documented in the dossier. VATS = 10 s
  accumulated away in 30 s, reset by >= 2 s on the road. Warning tests are driven at 20-80 km/h. A reviewed system
  moves its threshold from 3.5 s to 6 s at low speed (scoping review, Transportation Research Part F, 2026).
- **Eyes, not only the head.** In Mulhall 2023 "lizard" glances (eyes move, head still) were more frequent than
  "owl" glances (head moves): a head-only rule misses much of the distraction.
- **Why option C failed.** MediaPipe states that its iris tracking does not infer where a person looks; the
  `eyeLook*` blendshapes are made for expression and animation. Gaze needs an appearance-based model:
  L2CS-Net (ResNet-50, 23.9 M params, 16.5 GFLOPs, ~10 deg on Gaze360) is too heavy for the Pi 4;
  MobileGaze (yakhyo/gaze-estimation, MIT, MobileNetV2 / MobileOne, ONNX; an INT8 ONNX build is published by Arm)
  is the candidate. Unknowns: accuracy on our IR gray frames (trained on RGB Gaze360), Pi 4 latency. A 3 s rule
  needs gaze at 3-4 fps only, not 12.
- **Labelled data.** DMD (Vicomtech, github.com/Vicomtech/DMD-Driver-Monitoring-Dataset): real car, gaze zones,
  distraction actions, head pose, drowsiness; free for academic use through a download form. 2026 revision: RGB
  only (IR and depth removed), 14 subjects unrestricted. It would give the true false and true alert rates.

Next (team lead to decide): register for DMD; measure the head rule on its gaze labels; then MobileGaze on DMD and
on the Pi. Distraction stays silent until then.

## Open questions
- Distraction false alerts in real cars (SUST <= 19/h, reference 0.89/h): DMD labels, then MobileGaze, before it
  may sound.
- Whether distraction may be muted (implemented: no).
- Team lead sign-off on the proposed rule.
- Beep patterns: implemented 2026-11-24 in `wakeguard/io/patterns.py` (L1 3 short beeps once; L2 0.25/0.15 s; L3
  continuous; no face 1 short beep; fault 1 long beep; distraction double beep), all distinct (`tests/test_io.py`).
  To confirm by ear on the real buzzer.
- Whether "Hữu ích" acknowledges L1 or only gives RL a reward.
