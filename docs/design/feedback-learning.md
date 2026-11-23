---
status: draft
last-reviewed: 2026-11-06
---
# Per-driver adaptation (reinforcement learning)

## Scope
Lightweight RL (e.g. contextual bandit) over a few bounded scoring parameters, driver feedback via the Pi screen.

## Decisions (2026-11-06)
Background research: Claude Doc "WakeGuard × RL — Bản đồ kiến thức cần nắm để tích hợp sâu" (Driver_Rein_docs).
- Scope: **level A only**: a contextual bandit (Thompson Sampling) picks per-driver water-tank settings. Level B
  (choosing the alert action per event) and full RL are out of scope before 20/12.
- RL tunes the **warning (yellow) layer only**, inside documented bounds (warning threshold within [40, 80],
  always below critical by a margin). It **never** changes the critical threshold, the fast path
  (eyes closed > ~1.5 s → critical), the no-face rule, or the fact that critical cannot be muted.
- Reward: observed reaction after an alert plus the driver's "Hữu ích" / "Báo sai" buttons; a missed event costs far
  more than a false alarm; feedback given while the driver still looks drowsy is ignored.
- Feedback buttons are on a screen attached to the Pi (being designed).
- Inputs: the eye model (GRU, eyes only) or, until it exists, the `eyeBlink` rule; yawn comes from a `jawOpen` rule.
- Every alert is logged with its context and the probability of the chosen setting, so a new policy can be
  evaluated offline. The fixed water tank chooses deterministically, so its logs alone cannot evaluate another policy.

Open: exact state features, arm set (candidate warning thresholds), reward weights, logging schema.
