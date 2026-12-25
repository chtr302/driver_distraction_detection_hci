"""Bench the trained GRU folds against B0, with and without the water tank (dev machine only).

    WAKEGUARD_DATA=data/kaggle_pack python -m lab.eval.bench_gru RUN_DIR [RUN_DIR ...] --out bench.json

RUN_DIR = output of lab/training/train_gru.py (report.json + fold{k}_pred.npz: test-set logits per session).
Same person-disjoint folds as training; every threshold comes from the training side of the fold.

Decision per frame, three ways:
  gru_global  sigmoid(z / T) > threshold                        (one threshold for everyone)
  gru_offset  z - offset_driver > threshold_offset               (offset = median z over the driver's calibration
                                                                  frames at trip start; what the runtime can do)
  b0          B0 rule (eyeBlink over baseline, causal mean), fitted on the fold's NTHU training people
Then read either the raw frame decision or the water tank fed by it (lab/baselines/mlp/water_tank.py constants: +5 per
drowsy frame, -2 otherwise, warning at 50, critical at 100; one update per frame at 12 fps; no face = not drowsy).
Metrics:
  NTHU test person: event recall (alert level reached between event start and 1 s after its end), median time to
    detect, false alerts per hour (rising edges into the alert state that start on awake frames).
  UTA alert videos: false alerts per hour (self-reported alert driving, calibration frames excluded).
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from wakeguard.config import MAX_SCORE, SCORE_DECAY, SCORE_INCREMENT_MODEL, THRESHOLD_LV1, THRESHOLD_LV2
from lab.training.eye_dataset import DROWSY, _runs, load_all
from lab.training.eye_eval import threshold_at_fpr
from lab.eval.eval_b0 import fit_b0
from lab.training.train_gru import calib_offsets, folds, sigmoid

GRACE_S = 1.0


def tank(on: np.ndarray) -> np.ndarray:
    score, out = 0.0, np.zeros(len(on))
    for i, d in enumerate(on):
        score = min(MAX_SCORE, score + SCORE_INCREMENT_MODEL) if d else max(0.0, score - SCORE_DECAY)
        out[i] = score
    return out


def metrics(sessions: list[dict], alert: dict[str, np.ndarray]) -> dict:
    """alert: session -> bool per frame (in the alert state)."""
    ev, hits, delays, fa, awake_s, fa_uta, uta_s = 0, 0, [], 0, 0.0, 0, 0.0
    for s in sessions:
        t = s["t_ms"] / 1000
        a = alert[s["session"]]
        rise = np.flatnonzero(a[1:] & ~a[:-1]) + 1
        dt = np.diff(t, prepend=t[0])
        if s["source"] == "uta":
            if s["level"] != "alert":
                continue
            ok = ~s["calib"]
            uta_s += float(dt[ok & (dt < 1)].sum())
            fa_uta += int(ok[rise].sum())
            continue
        awake = s["target"] == 0
        awake_s += float(dt[awake & (dt < 1)].sum())
        fa += int(awake[rise].sum())
        for i, j in _runs(s["label"]):
            if s["label"][i] not in DROWSY:
                continue
            ev += 1
            w = np.flatnonzero((t >= t[i]) & (t <= t[j - 1] + GRACE_S) & a)
            if len(w):
                hits += 1
                delays.append(float(t[w[0]] - t[i]))
    return {"events": ev, "event_recall": hits / ev if ev else None,
            "detect_s_median": float(np.median(delays)) if delays else None,
            "nthu_false_alerts_per_h": fa / awake_s * 3600 if awake_s else None,
            "uta_alert_false_alerts_per_h": fa_uta / uta_s * 3600 if uta_s else None}


def bench_run(run: Path, sessions: list[dict]) -> dict:
    report = json.loads((run / "report.json").read_text())
    by_fold = {f["fold"]: f for f in report["folds"]}
    out = {}
    for k, (test_p, train_p) in enumerate(folds(sessions)):
        if k not in by_fold:
            continue
        f = by_fold[k]
        test = [s for s in sessions if s["person"] in test_p]
        z = np.load(run / f"fold{k}_pred.npz")
        preds = {s["session"]: z[s["session"]].astype(np.float32) for s in test}
        off = calib_offsets(test, preds)
        dec = {
            "gru_global": {s["session"]: sigmoid(preds[s["session"]][0] / f["t_episode"]) > f["threshold"] for s in test},
            "gru_offset": {s["session"]: (preds[s["session"]][0] - off[s["session"]]) > f["threshold_offset_logit"]
                           for s in test},
        }
        nthu_train = [s for s in sessions if s["person"] in train_p and s["source"] != "uta"]
        b0 = fit_b0(nthu_train)
        thr_b0 = threshold_at_fpr(nthu_train, {s["session"]: b0(s) for s in nthu_train})
        dec["b0"] = {s["session"]: b0(s) > thr_b0 for s in test}
        res = {}
        for name, d in dec.items():
            d = {s: v & sessions_by[s]["found"] for s, v in d.items()}
            res[name + "_frame"] = metrics(test, d)
            levels = {s: tank(v) for s, v in d.items()}
            res[name + "_tank_warning"] = metrics(test, {s: v >= THRESHOLD_LV1 for s, v in levels.items()})
            res[name + "_tank_critical"] = metrics(test, {s: v >= THRESHOLD_LV2 for s, v in levels.items()})
        out[k] = res
        print(f"{run.name} fold {k} done", flush=True)
    # mean over folds
    names = next(iter(out.values())).keys()
    mean = {}
    for n in names:
        mean[n] = {}
        for key in ["event_recall", "detect_s_median", "nthu_false_alerts_per_h", "uta_alert_false_alerts_per_h"]:
            v = [out[k][n][key] for k in out if out[k][n][key] is not None]
            mean[n][key] = round(float(np.mean(v)), 3) if v else None
        mean[n]["events"] = sum(out[k][n]["events"] for k in out)
    return {"summary_report": report.get("summary"), "mean_over_folds": mean, "per_fold": out}


sessions_by: dict[str, dict] = {}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("runs", type=Path, nargs="+")
    ap.add_argument("--out", type=Path)
    args = ap.parse_args()
    sessions = [s for s in load_all(uta=True) if s["source"] != "own"]
    sessions_by.update({s["session"]: s for s in sessions})
    result = {r.name: bench_run(r, sessions) for r in args.runs}
    for r, v in result.items():
        print(f"\n== {r}")
        for n, m in v["mean_over_folds"].items():
            print(f"  {n:24s} {m}")
    if args.out:
        args.out.write_text(json.dumps(result, indent=1), encoding="utf-8")


if __name__ == "__main__":
    main()
