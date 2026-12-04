"""Offline simulation: can a bandit over the L1 arms learn a driver in a realistic number of driving hours?
(docs/design/feedback-learning.md, docs/SPEC.md T5). Dev machine, evaluation only, about 90 s.

    python3 lab/eval/rl_sim.py            # from the repo root; needs data/processed and runs/v3/C_s{0,1,2}

Simulated driver = one person of the out-of-fold data (NTHU-18 and UTA; SUST clips are 10 s, no L1 window fits).
Every recording is run once through the product's L1Arm (arm state restarts per recording, as in ncap.py). A trip is
TRIP_S of that person's recordings drawn with replacement; mix "recorded" keeps the person's own drowsy share,
"road" makes ROAD_DROWSY of the draws drowsy recordings. One arm is Thompson-sampled per trip and only it sounds.
The driver presses with probability p_press, always truthfully, PRESS_DELAY_S after the alert.

Rewards (every arm is updated, "fired" = it had an onset within the 5 min around the sounding alert):
  "useful" (drowsy data): fired +1, silent -5;  valid "false alarm" (awake data): fired -1, silent +1.
  L2/L3 closure (no button needed): arm had an onset in the previous 5 min +1, else -5.
Beta posterior per arm: a reward r adds |r| to alpha (r > 0) or beta (r < 0).
Ground truth ("best arm"): the same table applied to all of the person's data with every alert episode (onsets of any
arm within 5 min of the first) labelled, i.e. independent of which arm sounds and of button presses.
"settled at h" = after h driving hours the posterior-mean arm stays in the best set until the horizon; a run whose
last wrong pick is in the final SETTLE_TAIL of the horizon counts as not settled (">H").
"""
from __future__ import annotations

import argparse
import contextlib
import io
import json
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path.cwd()
sys.path[:0] = [str(ROOT), str(ROOT / "lab/eval/alert_eval")]
with contextlib.redirect_stdout(io.StringIO()):
    import ncap as N  # runs the whole ncap report on import; only its data and helpers are used here
from wakeguard import config as C  # noqa: E402
from wakeguard.rules.drowsiness import DEFAULT_ARM, DEFAULT_ARMS, L1Arm  # noqa: E402

ARMS = list(DEFAULT_ARMS)
K = len(ARMS)
A2 = ARMS.index(DEFAULT_ARM)
EPISODE_S = C.L1_REFRACTORY_S     # "same alert" window and the L2 look-back
VALID_L2_S = 120.0                # a "false alarm" press is ignored if L2 follows within this
USEFUL = (1.0, -5.0)              # (fired, silent)
FALSE = (-1.0, 1.0)
CLOSURE = (1.0, -5.0)
PRIOR = {"A2": (np.where(np.arange(K) == A2, 7.0, 5.0), np.where(np.arange(K) == A2, 3.0, 5.0)),  # mean .7 vs .5
         "flat": (np.ones(K), np.ones(K))}
P_PRESS = (0.3, 0.6, 1.0)
ROAD_DROWSY = 0.1
TRIP_S = 1800.0
PRESS_DELAY_S = 10.0
SETTLE_TAIL = 0.2


def mean_arm(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Posterior-mean arm per seed; an exact tie stays with the default arm."""
    return (a / (a + b) + 1e-9 * (np.arange(K) == A2)).argmax(1)


def table(fired: np.ndarray, rule: tuple[float, float]) -> np.ndarray:
    return np.where(fired, rule[0], rule[1])


def episodes(onsets: list[np.ndarray]) -> list[tuple[float, np.ndarray]]:
    """(start time, fired per arm) of the union of all arms' onsets, grouped within EPISODE_S of the first."""
    out: list[tuple[float, np.ndarray]] = []
    for t, j in sorted((t, j) for j, on in enumerate(onsets) for t in on):
        if not out or t - out[-1][0] >= EPISODE_S:
            out.append((t, np.zeros(K, bool)))
        out[-1][1][j] = True
    return out


def analyse(g: str, s: dict, e: np.ndarray, aw: np.ndarray) -> dict:
    """One recording: arm onsets (product code), L2 onsets, ground-truth reward, awake hours, reach."""
    n = len(e)
    if g == "nthu_framed":
        valid, drowsy, awake = ~np.isnan(s["target"]), s["target"] == 1, s["target"] == 0
    else:
        is_drowsy = g.endswith(("sleepy", "drowsy"))
        valid, drowsy, awake = aw, np.full(n, is_drowsy), (np.zeros(n, bool) if is_drowsy else aw)
    onsets = []
    for p in DEFAULT_ARMS.values():
        arm = L1Arm(p)
        on = np.array([arm.step(i / N.FPS, bool(s["found"][i]), None if e[i] == -9 else float(e[i])) for i in range(n)])
        onsets.append(np.flatnonzero(on & valid) / N.FPS)
    closed = N.runlen(N.closure(s, "p_0.3_0.7")) == int(C.L2_CLOSED_S * N.FPS)
    l2 = np.flatnonzero(closed & ~s["calib"]) / N.FPS
    truth_l1 = sum((table(f, USEFUL if drowsy[int(round(t * N.FPS))] else FALSE) for t, f in episodes(onsets)),
                   np.zeros(K))
    return with_l2({"group": g, "name": s["session"], "dur": n / N.FPS, "drowsy_pool": g not in ("n18_awake", "uta_awake"),
            "onsets": onsets, "l2": l2, "drowsy": drowsy, "e": e, "truth_l1": truth_l1,
            "awake_h": awake.sum() / N.FPS / 3600,
            "fa": np.array([awake[np.round(on * N.FPS).astype(int)].sum() for on in onsets], float),
            "reach": np.array([len(on) > 0 for on in onsets]) if g in ("n18_sleepy", "uta_drowsy") else None}, "all")


def with_l2(r: dict, mode: str) -> dict:
    """Adds the L2/L3 rewards and the ground truth. mode: "all" closure onsets, "first" (one per EPISODE_S), "none"."""
    used: list[float] = []
    for t in r["l2"] if mode != "none" else []:
        if mode == "all" or not used or t - used[-1] >= EPISODE_S:
            used.append(t)
    auto = np.array([table(np.array([((on <= t) & (on >= t - EPISODE_S)).any() for on in r["onsets"]]), CLOSURE)
                     for t in used]).reshape(-1, K)
    return {**r, "auto": auto, "truth": r["truth_l1"] + auto.sum(0)}


def button_events(r: dict, delay: float) -> list[np.ndarray]:
    """Per sounding arm: (events, K) rewards the driver's button would give for each of its alerts."""
    out = []
    for c, p in enumerate(DEFAULT_ARMS.values()):
        rows = []
        for t in r["onsets"][c]:
            k = int(round(t * N.FPS))
            fired = np.array([(np.abs(on - t) <= EPISODE_S).any() for on in r["onsets"]])
            if r["drowsy"][k]:
                rows.append(table(fired, USEFUL))
                continue
            if delay >= 0:  # validation of "false alarm"; delay < 0 switches it off (sensitivity)
                j = min(k + int(delay * N.FPS), len(r["e"]) - 1)
                if r["e"][j] > p.delta or ((r["l2"] >= t) & (r["l2"] <= t + VALID_L2_S)).any():
                    continue
            rows.append(table(fired, FALSE))
        out.append(np.array(rows).reshape(-1, K))
    return out


def tensors(recs: list[dict], delay: float) -> dict:
    ev = [button_events(r, delay) for r in recs]
    E = max([len(x) for per in ev for x in per] + [1])
    btn = np.zeros((len(recs), K, E, K))
    for i, per in enumerate(ev):
        for c, x in enumerate(per):
            btn[i, c, :len(x)] = x
    return {"btn": btn,
            "auto_a": np.array([np.maximum(r["auto"], 0).sum(0) for r in recs]),
            "auto_b": np.array([np.maximum(-r["auto"], 0).sum(0) for r in recs]),
            "n_auto": np.array([len(r["auto"]) for r in recs], float),
            "dur": np.array([r["dur"] for r in recs]), "truth": np.array([r["truth"] for r in recs]),
            "alerts": np.array([[len(on) for on in r["onsets"]] for r in recs], float),
            "drowsy": np.array([r["drowsy_pool"] for r in recs])}


def simulate(T: dict, p_press: float, mix: str, best: np.ndarray, prior: str, road: float, seeds: int, hours: float,
             rng) -> dict:
    """All seeds side by side. Returns settle hours, final arm, regret and alert rate per seed."""
    dur, is_d = T["dur"], T["drowsy"]
    weight = (np.ones(len(dur)) if mix == "recorded"  # uniform draws keep the person's own drowsy time share
              else np.where(is_d, road / is_d.sum(), (1 - road) / (~is_d).sum()))
    cdf = np.cumsum(weight / weight.sum())
    width = int(np.ceil(TRIP_S / dur.min())) + 1
    a = np.tile(PRIOR[prior][0], (seeds, 1))
    b = np.tile(PRIOR[prior][1], (seeds, 1))
    h = np.zeros(seeds)
    wrong_until = np.zeros(seeds)  # hours at the last moment the posterior-mean arm was not a best arm
    regret, regret_a1, alerts, drowsy_s = (np.zeros(seeds) for _ in range(4))
    n_btn, n_l2, btn_until, l2_until = (np.zeros(seeds) for _ in range(4))
    n_trips = int(np.ceil(hours * 3600 / TRIP_S))
    for _ in range(n_trips):
        c = rng.beta(a, b).argmax(1)
        i = np.minimum(np.searchsorted(cdf, rng.random((seeds, width))), len(dur) - 1)
        use = np.cumsum(dur[i], 1) - dur[i] < TRIP_S          # recordings until the trip is long enough
        wrong = ~best[mean_arm(a, b)]
        h += (dur[i] * use).sum(1) / 3600
        wrong_until[wrong] = h[wrong]
        btn = T["btn"][i, c[:, None]]                         # (seeds, width, events, K)
        pressed = (rng.random(btn.shape[:3]) < p_press) & use[:, :, None]
        r = btn * pressed[..., None]
        n_btn += (r != 0).any(3).sum((1, 2))
        n_l2 += (T["n_auto"][i] * use).sum(1)
        btn_until[wrong], l2_until[wrong] = n_btn[wrong], n_l2[wrong]
        a += np.maximum(r, 0).sum((1, 2)) + (T["auto_a"][i] * use[..., None]).sum(1)
        b += np.maximum(-r, 0).sum((1, 2)) + (T["auto_b"][i] * use[..., None]).sum(1)
        regret += ((T["truth"][i][..., A2] - T["truth"][i, c[:, None]]) * use).sum(1)
        regret_a1 += ((T["truth"][i][..., ARMS.index("A1")] - T["truth"][i, c[:, None]]) * use).sum(1)
        alerts += (T["alerts"][i, c[:, None]] * use).sum(1)
        drowsy_s += (dur[i] * (use & is_d[i])).sum(1)
    final = mean_arm(a, b)
    wrong_until[~best[final]] = h[~best[final]]
    never = wrong_until > (1 - SETTLE_TAIL) * h
    inf = lambda x: np.where(never, np.inf, x)  # noqa: E731
    return {"settle_h": inf(wrong_until), "settle_btn": inf(btn_until), "settle_l2": inf(l2_until), "final": final,
            "regret_100h": regret / h * 100,
            "regret_a1_100h": regret_a1 / h * 100, "alerts_h": alerts / h, "btn_h": n_btn / h, "l2_h": n_l2 / h,
            "drowsy_share": drowsy_s / (h * 3600)}


def person_metrics(recs: list[dict]) -> dict:
    awake_h = sum(r["awake_h"] for r in recs)
    reach = np.array([r["reach"] for r in recs if r["reach"] is not None], float).reshape(-1, K)
    return {"awake_h": awake_h, "fa": sum(r["fa"] for r in recs), "reach_n": len(reach), "reach_hit": reach.sum(0),
            "truth": sum(r["truth"] for r in recs), "alerts": sum(np.array([len(o) for o in r["onsets"]]) for r in recs),
            "l2": sum(len(r["l2"]) for r in recs)}


def run(people: dict, mix: str, p_press: float, args, prior: str = "A2", delay: float = PRESS_DELAY_S,
        l2: str = "all", road: float = ROAD_DROWSY) -> dict:
    rng = np.random.default_rng([args.seed, int(p_press * 10), mix == "road"])
    out = {}
    for name, recs in people.items():
        recs = [with_l2(r, l2) for r in recs]
        m = person_metrics(recs)
        best = m["truth"] >= m["truth"].max() - 1e-9
        s = simulate(tensors(recs, delay), p_press, mix, best, prior, road, args.seeds, args.hours, rng)
        kind = "no_signal" if best.all() else "a2_best" if best[A2] else "learn"
        out[name] = {
            "kind": kind, "best": [ARMS[j] for j in np.flatnonzero(best)], "truth_reward": m["truth"].tolist(),
            "settle_h_median": float(np.median(s["settle_h"])),  # inf = more than half of the seeds never settle
            "settle_h_seeds": s["settle_h"].tolist(), "settled_share": float(np.isfinite(s["settle_h"]).mean()),
            "settle_presses_median": float(np.median(s["settle_btn"])), "settle_l2_median": float(np.median(s["settle_l2"])),
            "presses_per_h": float(s["btn_h"].mean()), "l2_per_h": float(s["l2_h"].mean()),
            "final_arm_counts": {ARMS[j]: int((s["final"] == j).sum()) for j in range(K)},
            "regret_vs_a2_per_100h": float(s["regret_100h"].mean()),
            "regret_vs_a1_per_100h": float(s["regret_a1_100h"].mean()), "alerts_per_h": float(s["alerts_h"].mean()), "drowsy_share": float(s["drowsy_share"].mean()),
            "fa_h_learned": float(m["fa"][s["final"]].mean() / m["awake_h"]), "fa_h_a2": float(m["fa"][A2] / m["awake_h"]),
            "fa_learned": float(m["fa"][s["final"]].mean()), "fa_a2": float(m["fa"][A2]), "awake_h": m["awake_h"],
            "reach_learned": float(m["reach_hit"][s["final"]].mean() / m["reach_n"]),
            "reach_a2": float(m["reach_hit"][A2] / m["reach_n"]), "reach_n": m["reach_n"]}
    return out


def held_out(people: dict) -> dict:
    """Is a personal choice worth anything on recordings it was not chosen on? Split each NTHU person's recordings in
    two halves (alternating within each kind), pick the best arm on one (A2 if it ties), score it on the other, swap.
    UTA has one awake and one drowsy video per person, so no split is possible there."""
    tot = {k: np.zeros(5) for k in ("personal", "A1", "A2")}  # reward, false alerts, awake h, drowsy hit, drowsy n
    for name, recs in people.items():
        if not name.startswith("NTHU"):
            continue
        halves: list[list[dict]] = [[], []]
        seen: dict[str, int] = {}
        for r in sorted(recs, key=lambda r: r["name"]):
            halves[seen.setdefault(r["group"], 0) % 2].append(r)
            seen[r["group"]] += 1
        for fit, test in (halves, halves[::-1]):
            truth = person_metrics(fit)["truth"]
            pick = A2 if truth[A2] >= truth.max() else int(truth.argmax())
            m = person_metrics(test)
            for k, j in (("personal", pick), ("A1", ARMS.index("A1")), ("A2", A2)):
                tot[k] += [m["truth"][j], m["fa"][j], m["awake_h"], m["reach_hit"][j], m["reach_n"]]
    return {k: {"reward": float(v[0]), "fa": float(v[1]), "fa_h": float(v[1] / v[2]), "reach": float(v[3] / v[4])}
            for k, v in tot.items()}


def hrs(x: float, horizon: float) -> str:
    return f">{horizon:.0f}" if not np.isfinite(x) else f"{x:.0f}"


def quart(v: list[float], horizon: float, fmt=None) -> str:
    q = np.percentile(np.where(np.isfinite(v), v, 1e12), [50, 25, 75], method="nearest")
    f = fmt or (lambda x: hrs(x if x < 1e11 else np.inf, horizon))
    return f"{f(q[0])} [{f(q[1])}, {f(q[2])}]"


def summary(res: dict, horizon: float) -> dict:
    v = list(res.values())
    learn = [r for r in v if r["kind"] == "learn"]
    seeds = np.array([r["settle_h_seeds"] for r in learn])
    awake = sum(r["awake_h"] for r in v)
    reach_n = sum(r["reach_n"] for r in v)
    return {"people": len(v), "learn": len(learn), "a2_best": sum(r["kind"] == "a2_best" for r in v),
            "no_signal": sum(r["kind"] == "no_signal" for r in v),
            "a1_best_of_learn": sum("A1" in r["best"] for r in learn),
            "regret_vs_a1_mean": float(np.mean([r["regret_vs_a1_per_100h"] for r in v])),
            "settle_h": quart([r["settle_h_median"] for r in learn], horizon),
            "settle_presses": quart([r["settle_presses_median"] for r in learn], horizon),
            "settle_l2": quart([r["settle_l2_median"] for r in learn], horizon),
            "presses_per_h": float(np.mean([r["presses_per_h"] for r in v])),
            "l2_per_h": float(np.mean([r["l2_per_h"] for r in v])),
            "settled_within": {f"{h:.0f}h": float((seeds <= h).mean()) for h in (20, 50, 100, (1 - SETTLE_TAIL) * horizon)},
            "regret_all": quart([r["regret_vs_a2_per_100h"] for r in v], horizon, lambda x: f"{x:+.1f}"),
            "regret_mean": float(np.mean([r["regret_vs_a2_per_100h"] for r in v])),
            "regret_learn_mean": float(np.mean([r["regret_vs_a2_per_100h"] for r in learn])),
            "better_worse": [sum(r["regret_vs_a2_per_100h"] < -0.5 for r in v), sum(r["regret_vs_a2_per_100h"] > 0.5 for r in v)],
            "alerts_per_h": float(np.mean([r["alerts_per_h"] for r in v])),
            "drowsy_share": float(np.mean([r["drowsy_share"] for r in v])),
            "fa_h": [sum(r["fa_learned"] for r in v) / awake, sum(r["fa_a2"] for r in v) / awake],
            "reach": [sum(r["reach_learned"] * r["reach_n"] for r in v) / reach_n,
                      sum(r["reach_a2"] * r["reach_n"] for r in v) / reach_n]}


def print_people(mix: str, res: dict, horizon: float) -> None:
    print(f"\n== per person, mix '{mix}'. h = median hours to settle; reg = regret vs always-A2 (reward points per 100 h, "
          "negative = better than A2); FA/h and reach of the arm picked at the horizon ==")
    print(f"{'person':13s} {'kind':9s} {'best arm(s)':14s} {'A2 FA/h reach':>13s} | "
          + " | ".join(f"p={p}: {'h':>4s} {'reg':>6s} {'FA/h':>5s} {'reach':>5s}" for p in P_PRESS))
    for name, r in res[P_PRESS[0]].items():
        cells = [f"{'':7s}{hrs(res[p][name]['settle_h_median'], horizon):>4s} {res[p][name]['regret_vs_a2_per_100h']:+6.1f} "
                 f"{res[p][name]['fa_h_learned']:5.2f} {res[p][name]['reach_learned']:5.2f}" for p in P_PRESS]
        print(f"{name:13s} {r['kind']:9s} {','.join(r['best']):14s} {r['fa_h_a2']:7.2f} {r['reach_a2']:5.2f} | " + " | ".join(cells))


def print_overall(rows: list[tuple[str, dict]]) -> None:
    print("\n== overall (median [quartiles] across people; hours and settled shares over people whose best arm is not A2) ==")
    for label, s in rows:
        w = " ".join(f"{k} {x:.0%}" for k, x in s["settled_within"].items())
        print(f"{label}\n   people {s['people']}: best is not A2 {s['learn']} (A1 among the best for {s['a1_best_of_learn']}), A2 already best {s['a2_best']}, all arms tied "
              f"{s['no_signal']} | drowsy time {s['drowsy_share']:.0%}, per hour: sounding alerts {s['alerts_per_h']:.2f}, "
              f"valid presses {s['presses_per_h']:.2f}, L2 rewards {s['l2_per_h']:.2f}\n"
              f"   hours to settle {s['settle_h']} | runs settled within: {w}\n"
              f"   until settled: button presses {s['settle_presses']}, L2 rewards {s['settle_l2']}\n"
              f"   regret vs A2 per 100 h: median {s['regret_all']}, mean {s['regret_mean']:+.1f} (not-A2 people "
              f"{s['regret_learn_mean']:+.1f}); people better/worse than A2: {s['better_worse'][0]}/{s['better_worse'][1]}; vs always-A1 mean {s['regret_vs_a1_mean']:+.1f}\n"
              f"   pooled FA/h learned {s['fa_h'][0]:.2f} vs A2 {s['fa_h'][1]:.2f} | reach learned {s['reach'][0]:.2f} vs A2 {s['reach'][1]:.2f}")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--seeds", type=int, default=20)
    ap.add_argument("--hours", type=float, default=500.0, help="driving hours simulated per run (the horizon)")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default="runs/rl_sim")
    args = ap.parse_args()
    t0 = time.time()

    people: dict[str, list[dict]] = {}
    for g, v in N.groups.items():
        if not g.startswith("sust"):
            for s, _, e, aw in v:
                people.setdefault(s["person"], []).append(analyse(g, s, e, aw))
    excluded = sorted(k for k, v in people.items() if len({r["drowsy_pool"] for r in v}) < 2)
    # sorted: ncap's session order comes from a set, so it changes between runs and would change the random draws
    people = {k: sorted(people[k], key=lambda r: r["name"]) for k in sorted(people) if k not in excluded}

    recs = [r for v in people.values() for r in v]
    m = person_metrics(recs)
    print(f"{len(people)} people, {len(recs)} recordings, {sum(r['dur'] for r in recs) / 3600:.1f} h of data "
          f"({m['awake_h']:.2f} h awake); excluded (no awake or no drowsy recording): {excluded or 'none'}")
    for j, a in enumerate(ARMS):
        print(f"  {a}: alerts {m['alerts'][j]:.0f}, false {m['fa'][j]:.0f} ({m['fa'][j] / m['awake_h']:.2f}/h), "
              f"reach {m['reach_hit'][j] / m['reach_n']:.2f}, ground-truth reward {m['truth'][j]:+.0f}")
    print(f"  L2 closure onsets {m['l2']}")
    pa, pb = PRIOR["A2"]
    prior_share = np.bincount(np.random.default_rng(args.seed).beta(pa, pb, (100000, K)).argmax(1), minlength=K) / 1e5
    print("  prior: A2 Beta(7,3), others Beta(5,5); share of trips each arm sounds before any feedback: "
          + ", ".join(f"{a} {x:.0%}" for a, x in zip(ARMS, prior_share)))
    validation = {}  # false-alarm button events that survive validation, summed over the four sounding arms
    for d in (0.0, PRESS_DELAY_S, 30.0, -1.0):
        validation[d] = int(sum(len(x) - r["drowsy"][np.round(r["onsets"][c] * N.FPS).astype(int)].sum()
                                for r in recs for c, x in enumerate(button_events(r, d))))
    print("  'false alarm' presses that pass validation, by press delay (all arms): "
          + ", ".join(f"{'no validation' if d < 0 else f'{d:.0f} s'} {n}" for d, n in validation.items()))

    results, rows = {}, []
    for mix in ("recorded", "road"):
        res = {p: run(people, mix, p, args) for p in P_PRESS}
        print_people(mix, res, args.hours)
        for p in P_PRESS:
            results[f"{mix}/p{p}"] = {"people": res[p], "summary": summary(res[p], args.hours)}
            rows.append((f"mix {mix:8s} p_press {p}", results[f"{mix}/p{p}"]["summary"]))
    print_overall(rows)

    rows = []
    for src in ("UTA", "NTHU"):
        for key in ("recorded/p0.6", "road/p0.6"):
            sub = {k: v for k, v in results[key]["people"].items() if k.startswith(src)}
            rows.append((f"{src} people only: {key}", summary(sub, args.hours)))
            results[f"{src}/{key}"] = {"summary": rows[-1][1]}
    sens = [("flat prior Beta(1,1)", {"prior": "flat"}), ("press delay 30 s", {"delay": 30.0}),
            ("no 'false alarm' validation", {"delay": -1.0}), ("drowsy draws 2%", {"road": 0.02}),
            ("one L2 reward per 5 min", {"l2": "first"}), ("no L2 reward (buttons only)", {"l2": "none"}),
            ("buttons only, drowsy draws 2%", {"l2": "none", "road": 0.02})]
    for label, kw in sens:
        res = run(people, "road", 0.6, args, **kw)
        rows.append((f"sensitivity (road, p_press 0.6): {label}", summary(res, args.hours)))
        results[f"sens/{label}"] = {"people": res, "summary": rows[-1][1]}
        rows.append((f"   the same, UTA people only", summary({k: v for k, v in res.items() if k.startswith("UTA")}, args.hours)))
        results[f"sens/{label}/UTA"] = {"summary": rows[-1][1]}
    print_overall(rows)

    results["held_out_nthu"] = held_out(people)
    print("\n== held-out check (NTHU people, arm picked on one half of the recordings, scored on the other) ==")
    for k, v in results["held_out_nthu"].items():
        print(f"   {k:8s} reward {v['reward']:+.0f}  false alerts {v['fa']:.0f} ({v['fa_h']:.2f}/h)  reach {v['reach']:.2f}")

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    meta = {"arms": {k: vars(p) for k, p in DEFAULT_ARMS.items()}, "seeds": args.seeds, "hours": args.hours,
            "seed": args.seed, "trip_s": TRIP_S, "road_drowsy": ROAD_DROWSY, "press_delay_s": PRESS_DELAY_S,
            "prior": {k: [v[0].tolist(), v[1].tolist()] for k, v in PRIOR.items()}, "excluded": excluded,
            "false_alarm_valid_by_delay": validation}
    clean = lambda o: ({k: clean(v) for k, v in o.items()} if isinstance(o, dict)  # noqa: E731
                       else [clean(v) for v in o] if isinstance(o, list)
                       else None if isinstance(o, float) and not np.isfinite(o) else o)
    (out / "results.json").write_text(json.dumps(clean({"meta": meta, "results": results}), indent=1))
    print(f"\nwrote {out / 'results.json'} ({time.time() - t0:.0f} s; settle hours null = not settled)")


if __name__ == "__main__":
    main()
