---
status: draft
last-reviewed: 2026-12-05
---
# Per-driver adaptation (reinforcement learning)

State: **in the product since 2026-12-05** (T8, `wakeguard/learning/bandit.py`, see "Runtime (T8)"), simulated
offline before that (`lab/eval/rl_sim.py`). The runtime reward weights differ from the simulated ones.
Replaces the water-tank proposal of 2026-11-06.

## Scope
A bandit (Thompson sampling) picks which L1 drowsiness setting sounds for a driver. No context features yet. Choosing
the alert action per event and full RL are out of scope before 20/12.

## What it may change
- Only L1 (`wakeguard/rules/drowsiness.py`), inside `L1_BOUNDS` (`wakeguard/config.py`): window 60-120 s,
  delta 2.0-3.0, share 0.1-0.5. The 300 s refractory is fixed.
- It **never** touches L2/L3 (eye closure >= 2 s / 3 s), the no-face and fault rules, or the fact that L2/L3 cannot be
  muted.

## Arms
All four run on every frame; only the chosen one sounds, so one feedback tells what every arm did.

| Arm | window s, delta, share | False alerts / h | NTHU-18 sleepy reach | UTA drowsy reach |
|---|---|---|---|---|
| A1 | 60, 2.0, 0.2 | 0.89 | 0.72 | 0.23 |
| A2 (default) | 120, 2.0, 0.3 | 0.49 | 0.60 | 0.21 |
| A3 | 60, 3.0, 0.1 | 0.41 | 0.58 | 0.17 |
| A4 | 120, 3.0, 0.3 | 0.08 | 0.40 | 0.15 |

(`lab/eval/alert_eval/ncap.py`, out-of-fold, 12.3 awake hours including SUST.)

## Rewards (as simulated; the runtime table is under "Runtime (T8)")
"Fired" = the arm had an onset within 300 s of the sounding alert (before or after, so the product would apply the
update 300 s later).

| Signal | Arm fired | Arm silent |
|---|---|---|
| "Hữu ích" (alert on a drowsy driver) | +1 | -5 |
| Valid "Báo sai" (alert on an awake driver) | -1 | +1 |
| L2/L3 closure, looking back 300 s (no button needed) | +1 | -5 |

"Báo sai" is ignored if EMA > the sounding arm's delta at the press, or L2 follows within 2 min.

Posterior: one Beta per arm; reward r adds |r| to alpha (r > 0) or beta (r < 0). Prior used in the simulation: A2
Beta(7, 3), the others Beta(5, 5). One Thompson sample per trip. With this prior and no feedback yet, A2 sounds on
67% of trips and A1, A3, A4 on 11% each.

## Offline simulation (2026-12-04)
`python3 lab/eval/rl_sim.py` (about 90 s on the dev Mac; numbers in `runs/rl_sim/results.json`).

Setup: 65 people (18 NTHU-18, 47 UTA), 361 recordings, 22.8 h, 9.2 h awake. SUST is left out (10 s clips, no L1 window
fits), UTA32 too (no drowsy video). Arm state restarts at every recording. A trip is 30 min of one person's recordings
drawn with replacement; mix "recorded" keeps the person's drowsy share (about half), "road" draws drowsy recordings
10% of the time (1.13 sounding alerts/h on average). 500 h per run, 20 seeds, truthful presses 10 s after the alert
with probability p_press. The best arm of a person = highest reward on all their data with every alert episode
labelled; "settled" = the posterior mean stays on a best arm to the end (a wrong pick in the last 100 h = not settled).

Whom there is anything to learn for: A2 is not a best arm for 26 people (A1 is among the best for 20 of them), A2 is
already best for 6, and for 33 (all UTA, of 47) the four arms score the same.

Mix "road", the 26 people whose best arm is not A2 (median [quartiles]):

| p_press | Hours to settle | Runs settled within 20 / 50 / 400 h | Valid presses / h | L2 rewards / h |
|---|---|---|---|---|
| 0.3 | 2 [1, 5] | 88 / 93 / 96% | 0.26 | 3.0 |
| 0.6 | 1 [1, 4] | 93 / 96 / 96% | 0.53 | 3.0 |
| 1.0 | 1 [1, 2] | 94 / 96 / 96% | 0.88 | 3.0 |

Mix "recorded" settles in 1 h (median) at every p_press, with 19 L2 rewards/h.

Sensitivity (mix "road", p_press 0.6):

| Change | People with best arm not A2 | Hours to settle | Runs settled within 50 / 400 h |
|---|---|---|---|
| flat prior Beta(1, 1), ties to A2 | 26 | 1 [1, 2] | 96 / 96% |
| press 30 s after the alert | 26 | 1 [1, 2] | 96 / 96% |
| no "Báo sai" validation | 26 | 1 [1, 2] | 96 / 96% |
| drowsy recordings 2% of draws (0.44 alerts/h) | 26 | 4 [3, 14] | 88 / 96% |
| one L2 reward per 5 min | 23 | 3 [2, 9] | 95 / 96% |
| no L2 reward, buttons only | 16 | 13 [6, 16] | 84 / 88% |
| buttons only and 2% drowsy | 16 | 51 [33, 81] | 50 / 86% |

In the last row 8 of the 16 people need more than 50 h (median over seeds) or never settle.

Learned arm against always-A2, pooled over all 65 people, the same value at every p_press and both mixes:
false alerts 0.33/h vs 0.65/h, reach 0.62 vs 0.52 (always-A1: 1.19/h, 0.61). **These are in-sample**: the arm is
learned and scored on the same recordings. Regret against always-A2 (mix "road", p_press 0.6): median 0, mean -579
reward points per 100 h (negative = better than A2), 26 people better, 4 worse. Against always-A1: mean -153.
Per-person tables are printed by the script.

Held-out check (NTHU only; arm chosen on half of a person's recordings, scored on the other half, both ways):

| Policy | Reward | False alerts / h | Reach |
|---|---|---|---|
| personal choice | -184 | 0.66 (1 alert) | 0.72 |
| always A1 | -172 | 0.66 (1 alert) | 0.72 |
| always A2 | -1040 | 0.00 | 0.60 |

### Conclusion and recommendation
On replayed data the bandit does not need hundreds of hours for most people who have something to learn: median 1-4 h
with L2 rewards and 13 h with buttons only at about 1 alert/h, but 51 h with buttons only when drowsiness is rare, and
12% (10% drowsy) to 14% (2% drowsy) of buttons-only runs had not settled after 400 h. These times do not show that it
would help a driver: they come from 17-26 min of recordings per person repeated for hundreds of hours; the drowsy
recordings are dense in events (NTHU acted sleepiness especially); 33 of 65 people give no difference between arms;
and where there is a difference it is mostly "A1 beats A2" under this reward table, which on held-out NTHU recordings a
fixed A1 matches without any learning. **Recommendation: present reinforcement learning as a simulation study and keep
A2 in the product.** Revisit when drives longer than 1 h with real driver feedback exist.

### Limits
- Recordings are short (median 1.6 min; UTA about 10 min, longest 16 min); L1's refractory and window across a real long drive are untested.
- Feedback is generated from the labels: a truthful driver, a fixed press delay, no wrong or habitual presses.
- Resampling the same recordings has no day-to-day variation, so settling times are optimistic.
- Labels are per video (UTA, NTHU-18 weak sequences), so "drowsy data" includes awake minutes.
- 9.2 awake hours: the false-alert differences between arms rest on 1 to 11 alerts.
- With all rewards one person never settles (UTA36), a definition edge: two alerts exactly 300 s apart
  count as two episodes in the ground truth but fall within the +-300 s online matching.

## Runtime (T8)
The team lead asked for the bandit in the product (2026-12-05), overriding the recommendation above. The limits above
still apply: nothing shows yet that it helps a driver.

- **Choice.** At each trip start one Thompson sample over A1-A4 sets the sounding arm, before the trip log opens
  (`trip_start.active_arm`). The log gets `{"type": "rl_choice", "arm", "probs"}`; `probs` are the selection
  probabilities from 2000 Monte Carlo draws, kept so another policy can be evaluated offline.
- **State.** Per driver, in `profiles/<name>.json` under `"bandit"`: `{"arms": {name: [alpha, beta]}, "updates"}`.
  Loaded when the profile is selected, saved after each update. A missing or damaged entry means the prior
  (`RL_PRIOR`: A2 Beta(7, 3), others Beta(5, 5)). Delete the entry to reset a driver.
- **Rewards** (`wakeguard/config.py` `RL_REWARD_*`). **Provisional**: not fitted, and not the simulated table (a miss
  costs 1 here, 5 there), so the settling times and the in-sample comparison above do not carry over.

| Signal | Arm fired | Arm silent | "Fired" means an onset |
|---|---|---|---|
| Review "correct" of an L1 alert | +1 | 0 | within +-300 s of the alert |
| Review "wrong" of an L1 alert | -1 | +1 | within +-300 s of the alert |
| L2/L3 closure alert (once per alert, no button) | +1 | -1 | in the 300 s before it |

- **When.** A review given during the trip is applied 300 s after the alert, or at trip end if that comes first.
  A review after the trip counts at once; there is no EMA or "L2 follows" validation. The same answer twice counts
  once; a changed answer takes the earlier update back. The update goes to the driver of that trip. Reviews of L2/L3
  alerts and the `feedback` action (useful / false_alarm) do not move the posterior.
- **Log.** `{"type": "rl_update", "reason": "closure" | "review_correct" | "review_wrong", "arms": {name: reward},
  "posterior": ...}`, plus `alert_id`, `value` and `reverted` for reviews. After a trip it is appended to that trip's
  file, without `t`.
- **Status.** `/api/status` has `learning = {"arm", "probs", "updates"}`.
- **Safety.** The bandit returns only a name in `DEFAULT_ARMS` (clamped to `L1_BOUNDS`); it has no path to L2/L3,
  closure, arbiter or mute rules (`tests/test_bandit.py` checks L2 at 2.0 s and L3 at 3.0 s with each arm active).
  A failed update is printed and the monitor keeps running. `RL_ENABLED = False`: always A2, nothing learned.
- **Limits.** A driver with no feedback gets A4 (lowest reach) on about 11% of trips. A closure early in a trip counts
  arms as silent although their window (60 or 120 s, half with a face) may not have filled. Onsets of an earlier trip
  do not count, while the arms' 300 s refractory runs on across trips. A review still waiting for its window is lost
  for learning if the power is cut (the review itself stays in the log).

## Open questions (team lead)
- The reward table weighs a miss 5x a false alarm and therefore prefers A1 (ground truth total: A1 -455, A3 -977,
  A2 -1375, A4 -1899), while A2 was chosen for a budget of 0.5 false alerts/h. Which one states what we want? Either
  change the weights or reconsider the default arm.
- "Báo sai" validation: at the moment of the alert the EMA is above delta by construction, so an immediate press is
  always rejected (valid false-alarm events over all arms: 0 of 23 at 0 s, 8 at 10 s, 15 at 30 s). The rule needs a
  stated waiting time or another test.
- Decide whether exploration may sound A4 (lowest reach) for a driver with no feedback (it does today).
