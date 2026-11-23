---
status: draft
last-reviewed: 2026-11-23
---
# Scoring and alert levels

## Current implementation (until the change below is coded)
Constants live in `wakeguard/config.py` (MAX_SCORE 150, LV1 50, LV2 100, +5 model, +3 pose, -2 decay).
Logic in `wakeguard/rules/water_tank.py`: one water tank, counted per frame, drives both yellow (50) and red (100).

## Alert outputs (decided 2026-11-06)
| Level | Score | LED | Buzzer (`wakeguard/io/feedback.py`) | Mute |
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

## Proposed rule (2026-11-23, awaiting team lead sign-off)
Three layers, each with its own job:

| Layer | Trigger | Output | Mute |
|---|---|---|---|
| **L1 drowsiness** (state) | share of face frames in the last 120 s with EMA(z) > 2.0 is ≥ 30%; at least half the window has a face; then 5 min refractory | yellow LED + 3 short beeps once; message "Bạn đang buồn ngủ, hãy nghỉ" stays on screen until acknowledged or 5 min | beep only |
| **L2 microsleep** | eyes closed continuously ≥ 2.0 s | red LED, 0.25 s on / 0.15 s off until the eyes are open again for 1 s | **no** |
| **L3 sleep** | eyes closed continuously ≥ 3.0 s (≥ 6 s: same, plus message "không phản hồi") | red LED, continuous tone until the eyes are open again for 2 s | **no** |
| **No face** | no face for > 10 s after calibration | screen message; one beep at onset, at most once every 5 min | n/a |

Rules shared by all layers:
- Eyes closed = both `eyeBlink` > the driver's calibration baseline + 0.3 **and** both EARs < 0.7 × baseline EAR.
  Relative to the driver, not an absolute value, because the absolute `eyeBlink` depends on the camera (own sessions
  sit at 0.43 with the eyes open).
- L2/L3 run from the first frame, during calibration too, with population baselines until calibration ends. Euro
  NCAP has no learning period for microsleep/sleep, and today's 30 s calibration is a blind spot.
- Timings are in seconds, not frames, so a slower Pi keeps the same behaviour.
- RL (`feedback-learning.md`) may move only the L1 parameters, inside bounds already measured below:
  delta in [2.0, 3.0], share in [0.1, 0.5], window in {60, 120} s. It never changes L2, L3 or the no-face rule.
- L1's display level for the dashboard is the 120 s share (0–100%) with its threshold, instead of the tank.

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

### Limits of these numbers
- 12.3 awake hours resolve about 0.08/h (one event). The microsleep and sleep budgets (0.01 and 0.005/h) cannot be
  checked without more than 100 h of awake driving.
- No recording is longer than about 10 min; L1's 5 min refractory and long-drive behaviour are untested.
- SUST (real car) clips are 10 s each, too short for a 120 s window, so SUST is not in the L1 TPR.
- All sources are IR or daylight datasets; the Mac webcam and the Pi camera in the car are not measured.
- The UTA drowsy TPR (0.43 combined) is close to the 40% indicative value; NTHU-18 is above it.

## Open questions
- Team lead sign-off on the proposed rule.
- Exact beep patterns for L1/L2/L3 on the existing buzzer (they must sound different).
- Whether "Hữu ích" acknowledges L1 or only gives RL a reward.
