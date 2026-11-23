"""Pure GRU vs the 3-layer design, on the saved test predictions of one GRU run (dev machine only).

    WAKEGUARD_DATA=data/kaggle_pack python -m lab.eval.compare_arch runs/gru_v2/gru_h48 --out runs/gru_v2/compare.json

Both arms share the GRU episode head with the per-driver calibration offset feeding the water tank
(wakeguard/config.py: +5 drowsy frame, -2 otherwise, warning 50, critical 100). Same person-disjoint folds.
  pure      water tank only: warning (yellow) at 50, critical (red) at 100.
  3-layer   + layer 1, closure rule: eyes closed (mean eyeBlink minus the driver's baseline > DELTA) for
              >= CLOSED_S without a break -> critical at once (fast path, cannot be muted);
            + layer 3, fatigue: every 30 s, mean fatigue probability over the last 60 s (temperature from the
              inner folds) > 0.5 -> warning. A probability calibrated on balanced alert/drowsy videos, so 0.5 needs
              nothing from the test people.
  proposed  red from the closure rule only, yellow from the tank (>= 50) or the rule, fatigue not an alarm
            (added after the first comparison: tank-driven red gave 32 critical false alerts/h on NTHU awake frames).
Metrics:
  NTHU (frame labels): event recall and median time to the first alert (any level), false alerts per hour on awake
    frames for any level and for critical alone (critical cannot be muted, so its false alarms cost most).
  UTA alert videos: false alerts per hour (any level / critical).
  UTA drowsy videos: share of videos with at least one alert after calibration, median minutes to the first one.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from wakeguard.config import THRESHOLD_LV1, THRESHOLD_LV2
from lab.training.eye_dataset import DROWSY, _runs, load_all
from lab.eval.bench_gru import tank
from lab.training.train_gru import calib_offsets, folds, sigmoid, FPS

DELTAS = [0.2, 0.3, 0.4]
CLOSED_S = 1.5
WIN_S, STRIDE_S = 60.0, 30.0


def closure_alarm(s: dict, delta: float) -> np.ndarray:
    """True on frames where the eyes have been closed for >= CLOSED_S (face lost breaks the run)."""
    closed = s["found"] & (s["x"][:, :2].mean(1) > delta)
    t = s["t_ms"] / 1000
    out, start = np.zeros(len(t), bool), None
    for i, c in enumerate(closed):
        start = (start if start is not None else t[i]) if c else None
        out[i] = c and t[i] - start >= CLOSED_S
    return out


def fatigue_alarm(s: dict, zf: np.ndarray, temp: float) -> np.ndarray:
    """Warning held for STRIDE_S after each 30 s check where the 60 s mean fatigue probability > 0.5."""
    t = s["t_ms"] / 1000
    pf = sigmoid(zf / temp)
    ok = s["found"] & ~s["calib"]
    out = np.zeros(len(t), bool)
    for te in np.arange(t[0] + WIN_S, t[-1] + 1e-9, STRIDE_S):
        m = ok & (t > te - WIN_S) & (t <= te)
        if m.sum() >= 0.5 * WIN_S * FPS and pf[m].mean() > 0.5:
            out[(t > te) & (t <= te + STRIDE_S)] = True
    return out


def evaluate(test: list[dict], any_alert: dict, crit: dict) -> dict:
    r = {"events": 0, "hits": 0, "delays": [], "awake_s": 0.0, "fa_any": 0, "fa_crit": 0,
         "uta_alert_s": 0.0, "uta_fa_any": 0, "uta_fa_crit": 0, "uta_drowsy": 0, "uta_drowsy_hit": 0, "uta_first_min": [],
         "uta_alert_videos": 0, "uta_alert_hit": 0, "uta_alert_on_s": 0.0, "uta_drowsy_s": 0.0, "uta_drowsy_on_s": 0.0}
    for s in test:
        t = s["t_ms"] / 1000
        dt = np.diff(t, prepend=t[0])
        a, c = any_alert[s["session"]], crit[s["session"]]
        ra = np.flatnonzero(a[1:] & ~a[:-1]) + 1
        rc = np.flatnonzero(c[1:] & ~c[:-1]) + 1
        if s["source"] == "uta":
            ok = ~s["calib"]
            if s["level"] == "alert":
                r["uta_alert_s"] += float(dt[ok & (dt < 1)].sum())
                r["uta_fa_any"] += int(ok[ra].sum())
                r["uta_fa_crit"] += int(ok[rc].sum())
                r["uta_alert_videos"] += 1
                r["uta_alert_hit"] += int((a & ok).any())
                r["uta_alert_on_s"] += float(dt[a & ok & (dt < 1)].sum())
            elif s["level"] == "drowsy":
                r["uta_drowsy"] += 1
                r["uta_drowsy_s"] += float(dt[ok & (dt < 1)].sum())
                r["uta_drowsy_on_s"] += float(dt[a & ok & (dt < 1)].sum())
                hit = np.flatnonzero(a & ok)
                if len(hit):
                    r["uta_drowsy_hit"] += 1
                    r["uta_first_min"].append(float((t[hit[0]] - t[0]) / 60))
            continue
        awake = s["target"] == 0
        r["awake_s"] += float(dt[awake & (dt < 1)].sum())
        r["fa_any"] += int(awake[ra].sum())
        r["fa_crit"] += int(awake[rc].sum())
        for i, j in _runs(s["label"]):
            if s["label"][i] not in DROWSY:
                continue
            r["events"] += 1
            w = np.flatnonzero((t >= t[i]) & (t <= t[j - 1] + 1.0) & a)
            if len(w):
                r["hits"] += 1
                r["delays"].append(float(t[w[0]] - t[i]))
    return r


def finish(rs: list[dict]) -> dict:
    tot = {k: (sum(r[k] for r in rs) if not isinstance(rs[0][k], list) else sum((r[k] for r in rs), [])) for k in rs[0]}
    h = lambda n, s: round(n / s * 3600, 1) if s else None
    return {"nthu_events": tot["events"], "nthu_event_recall": round(tot["hits"] / tot["events"], 3),
            "nthu_detect_s_median": round(float(np.median(tot["delays"])), 2) if tot["delays"] else None,
            "nthu_false_alerts_per_h_any": h(tot["fa_any"], tot["awake_s"]),
            "nthu_false_alerts_per_h_critical": h(tot["fa_crit"], tot["awake_s"]),
            "nthu_awake_min": round(tot["awake_s"] / 60, 1),
            "uta_alert_false_alerts_per_h_any": h(tot["uta_fa_any"], tot["uta_alert_s"]),
            "uta_alert_false_alerts_per_h_critical": h(tot["uta_fa_crit"], tot["uta_alert_s"]),
            "uta_alert_hours": round(tot["uta_alert_s"] / 3600, 1),
            "uta_alert_videos_alerted": f"{tot['uta_alert_hit']}/{tot['uta_alert_videos']}",
            "uta_alert_time_in_alarm": round(tot["uta_alert_on_s"] / tot["uta_alert_s"], 3) if tot["uta_alert_s"] else None,
            "uta_drowsy_videos_alerted": f"{tot['uta_drowsy_hit']}/{tot['uta_drowsy']}",
            "uta_drowsy_time_in_alarm": round(tot["uta_drowsy_on_s"] / tot["uta_drowsy_s"], 3) if tot["uta_drowsy_s"] else None,
            "uta_drowsy_first_alert_min_median": round(float(np.median(tot["uta_first_min"])), 1) if tot["uta_first_min"] else None}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("run", type=Path)
    ap.add_argument("--out", type=Path)
    args = ap.parse_args()
    sessions = [s for s in load_all(uta=True) if s["source"] != "own"]
    report = json.loads((args.run / "report.json").read_text())
    by_fold = {f["fold"]: f for f in report["folds"]}
    arms = ["pure"] + [f"3layer_d{d}" for d in DELTAS] + [f"rule_only_d{d}" for d in DELTAS] + ["pure+fatigue"] + [f"proposed_d{d}" for d in DELTAS]
    per = {a: [] for a in arms}
    for k, (test_p, _) in enumerate(folds(sessions)):
        f = by_fold[k]
        test = [s for s in sessions if s["person"] in test_p]
        z = np.load(args.run / f"fold{k}_pred.npz")
        pred = {s["session"]: z[s["session"]].astype(np.float32) for s in test}
        off = calib_offsets(test, pred)
        lvl = {s["session"]: tank(s["found"] & ((pred[s["session"]][0] - off[s["session"]]) > f["threshold_offset_logit"]))
               for s in test}
        fat = {s["session"]: fatigue_alarm(s, pred[s["session"]][1], f["t_fatigue"]) for s in test}
        warn = {k_: v >= THRESHOLD_LV1 for k_, v in lvl.items()}
        crit = {k_: v >= THRESHOLD_LV2 for k_, v in lvl.items()}
        per["pure"].append(evaluate(test, warn, crit))
        per["pure+fatigue"].append(evaluate(test, {k_: warn[k_] | fat[k_] for k_ in warn}, crit))
        for d in DELTAS:
            rule = {s["session"]: closure_alarm(s, d) for s in test}
            per[f"3layer_d{d}"].append(evaluate(test, {k_: warn[k_] | fat[k_] | rule[k_] for k_ in warn},
                                                {k_: crit[k_] | rule[k_] for k_ in crit}))
            per[f"rule_only_d{d}"].append(evaluate(test, rule, rule))
            # red from the closure rule only; the tank gives yellow; fatigue is context, not an alarm
            per[f"proposed_d{d}"].append(evaluate(test, {k_: warn[k_] | rule[k_] for k_ in warn}, rule))
        print(f"fold {k} done", flush=True)
    out = {a: finish(v) for a, v in per.items()}
    for a, v in out.items():
        print(f"{a:16s} {v}")
    if args.out:
        args.out.write_text(json.dumps({"run": str(args.run), "arms": out}, indent=1), encoding="utf-8")


if __name__ == "__main__":
    main()
