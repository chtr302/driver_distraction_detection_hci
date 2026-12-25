---
status: draft (team lead review)
last-reviewed: 2026-11-28
---
# Detection architecture: tiers 0-3

How WakeGuard turns camera frames into alerts. Picture: `docs/diagrams/wakeguard-3-tier.html` (tiers 1-3) and
`docs/diagrams/wakeguard-overview.html` (one frame end to end). Alert outputs, measured rates and references:
`scoring-water-tank.md`. Model: `pipeline-gru.md`. Adaptation: `feedback-learning.md`.

Status words used below:
- **DECIDED**: implemented in `wakeguard/` and measured; changing it needs the team lead and new measurements.
- **PROPOSED**: design agreed in principle; thresholds are "TBD (measure)" until measured on the data listed.
  Never fill a TBD with a guess in code; measure first, then write the number here with its source.

## Why tiers
Each tier answers one question, so each can be tested alone and replaced without touching the others:

| Tier | Question | Output | Time scale |
|---|---|---|---|
| 0 Reliability | Can we trust this frame at all? | trust flag + reason | per frame |
| 1 Signals | What do eyes, head, mouth look like now, against this driver's normal? | numbers | per frame, short windows |
| 2 Events | What happened? | timestamped events | seconds |
| 3 Levels | What does the driver need to hear? | one command | seconds to minutes |

Two loops sit beside the tiers and never inside them: **calibration** (sets this driver's normal, tier 1) and
**adaptation / RL** (tunes how sensitive L1 is, tier 3). Neither may touch L2, L3, tier 0 or the fault rules.

Rule for all tiers: pure functions of time in seconds (no frame counts), no I/O, one module per rule under
`wakeguard/rules/` or `wakeguard/calibration/`, unit tests with synthetic frames, and a replay measurement on
recorded data before any threshold is accepted.

---

## Tier 0: reliability
Purpose: a monitor that cannot see must say so instead of reporting "awake" (Euro NCAP: within 10 s).

| Check | Rule | Status |
|---|---|---|
| Face present | no face > 10 s → `no_face`, state DEGRADED | DECIDED (`rules/health.py`) |
| Camera alive | no frame > 2 s → FAULT | DECIDED (`app.py`) |
| Processing speed | fps < 8 over 5 s → DEGRADED | DECIDED (`rules/health.py`) |
| Image quality | window checks: face ≥ 95%, brightness 40-220, fps ≥ 10 | DECIDED for calibration and collector (`calibration/quality.py`) |
| Calibrated | tier 1 deltas, L1 and distraction need a calibration | DECIDED (`state_machine.py`) |
| Power / heat | under-voltage, throttling or ≥ 80 °C → DEGRADED | PROPOSED (spec T3); shown on the device check page since 2026-12-25 (`io/power.py`), no state change yet |
| Per-frame trust | face too small, extreme pose (\|yaw\| > TBD), eyes occluded (glasses glare): the frame's tier 2 events are not started on it | PROPOSED, thresholds TBD (measure on NTHU-18 glasses / night sequences) |

When tier 0 says "not trusted", tier 2 does not start new events from that frame; events already running keep
their timers (a head drop that loses the face must not end an L2).

---

## Tier 1: signals
All values relative to the driver's calibration baseline unless noted.

| Signal | Definition | Status |
|---|---|---|
| Eye closure | both `eyeBlink` > base + 0.3 AND both EAR < 0.7 × base EAR | DECIDED (`rules/closure.py`) |
| Closure duration | time since the last open frame | DECIDED |
| GRU score | ensemble of 3 GRU, offset by calibration, EMA α 0.12 | DECIDED (`model/gru_alarm.py`) |
| Head pose | pitch, yaw, roll minus calibration pose; pitch rate | DECIDED (`vision/features.py`) |
| Mouth opening | `jawOpen` blendshape, relative to baseline | PROPOSED (needs `jawOpen` added to the runtime inputs) |
| PERCLOS | share of time eyes closed (the closure rule above) over the last 60 s | PROPOSED, window and threshold TBD (measure on NTHU-18, UTA) |
| Blink rate and duration | blinks per minute; mean duration of closures 0.1-1.0 s | PROPOSED, TBD (measure) |

---

## Tier 2: events
Each event: start condition, end condition, exclusions (what it must not be confused with), data to measure on.

| Event | Start / end | Exclusions | Data | Status |
|---|---|---|---|---|
| Eye closure run | closure true continuously; ends on an open frame with a face | squint from sun: needs EAR drop too (already in the rule) | NTHU framed `eyes_closed`, NTHU-18 | DECIDED |
| Head drop (nod) | pitch falls faster than TBD °/s by more than TBD ° below baseline, within TBD s; or such a fall followed by face lost | looking at the dashboard: slow, no rebound, eyes open | NTHU-18 `head_nodding` frames, own `nodding` | PROPOSED |
| Yawn | jawOpen above TBD for ≥ TBD s | talking and laughing: mouth opens and closes quickly; measure the oscillation and exclude it | NTHU `yawning` sequences (jawOpen p95 0.62 vs 0.01, pipeline-gru.md), own `yawn` | PROPOSED |
| Long glance away | head off-road (yaw > 25°, pitch > +20° = looking down) accumulated ≥ 3 s, gaps < 0.5 s ignored | mirror checks: not separable with head pose alone (scoring-water-tank.md) | NTHU-18 `head_aside`, SUST | DECIDED, **silent** |
| VATS | off-road time ≥ 10 s within 30 s, reset by ≥ 2 s on road | as above | as above | PROPOSED, silent (spec T4) |

---

## Tier 3: levels
| Level | Fires on | Output | Mute | Status |
|---|---|---|---|---|
| L3 sleep | closure run ≥ 3 s (≥ 6 s adds "unresponsive") | red, continuous tone until eyes open 2 s | never | DECIDED |
| L2 microsleep | closure run ≥ 2 s | red, fast beeps until eyes open 1 s | never | DECIDED |
| L2 microsleep | head drop event | same as above | never | PROPOSED (after head-drop measurement) |
| L1 drowsiness | share of face frames with GRU EMA > 2.0 over 120 s ≥ 30%; 5 min refractory | yellow, 3 beeps once, message until acknowledged or 5 min | beep only | DECIDED (arm A2) |
| L1 drowsiness | fused fatigue evidence (below) | same | beep only | PROPOSED |

### L1 fusion (PROPOSED)
Today L1 reads one indicator (GRU). Proposal: L1 fires when the combined evidence over the window is high, where
evidence comes from the GRU share, yawns per 10 min, PERCLOS and slow blinks. Two candidate ways, to choose after
measuring each indicator alone:
- **Points**: each indicator above its own threshold adds points; L1 at ≥ TBD points. Transparent, no training.
- **Logistic score**: weights fitted on out-of-fold data (a few coefficients; fit on Kaggle or as a light eval).
Acceptance for either, under the same leave-one-fold-out procedure that chose today's L1
(`lab/eval/alert_eval/final.py`: 0.97 false alerts/h, reach 0.59 NTHU-18 sleepy / 0.19 UTA drowsy): fewer or equal
false alerts per hour and equal or higher reach.

### Escalation (PROPOSED)
The EU regulation allows warnings that "cascade and intensify until acknowledgement".
- L1 not acknowledged and the evidence still high when the refractory ends → L1 again with a stronger pattern and
  the message "Hãy dừng xe nghỉ".
- ≥ 2 L2 events within 10 min → persistent screen message "Dừng xe ngay" until the trip ends; sound unchanged.
- An L2/L3 always outranks escalation messages.
Times are proposals; check against the replay (how often they would fire on awake data).

### Arbiter (DECIDED)
One command per frame by priority: L3 > L2 > fault > distraction (silent by default) > no face > L1 > yawn >
degraded > calibrating > ok (`rules/arbiter.py`). Muting never silences L2/L3.

---

## Loops beside the tiers
**Calibration** (tier 1 baseline). DECIDED: first 30 s, restart if face < 50%. PROPOSED: Face ID-style gates and
slow clamped refinement (spec T7).

**Adaptation / RL** (tier 3, L1 only). Chooses one of the L1 arms A1-A4 per trip (or, if fusion is adopted, the
fusion threshold) within `L1_BOUNDS`. Learns from "Hữu ích" / "Báo sai" and from implicit outcomes (an L2/L3
without a prior L1 is a miss). Never touches L2, L3, tier 0, the arbiter priorities or muting. Whether it learns fast
enough is measured offline first (spec T5).

---

## Order of work (each step: measure → team lead picks thresholds → code → replay)
1. Measure head drop and yawn on the data above; report rates (false/h on awake data, reach on labelled events).
2. Code the accepted events in tier 2, wire head drop into L2 and yawns into the L1 evidence.
3. Measure PERCLOS and blink indicators; then decide on L1 fusion.
4. Escalation in the arbiter.
5. Tier 0 per-frame trust.
