"""Shared evaluation for the eye models (B0 rule, GRU, ...): same masks and metrics for every model (dev only).

A model is a function session -> per-frame score (higher = more drowsy). Frames without a face hold the last score
(the product keeps the last state), but frame-level metrics use face-found, scored frames only.

Metrics per held-out person, threshold chosen on the OTHER people only (awake false-positive rate 5%):
  frame AUC; TPR / FPR at the threshold;
  false alerts per hour on awake frames (rising edges of score > threshold);
  event recall and time to detect: an event is a run of a drowsy label (eyes_half / eyes_closed / nodding / drowsy),
  detected if the score crosses the threshold between its start and 1 s after its end.
"""
from __future__ import annotations

from typing import Callable

import numpy as np
from sklearn.metrics import roc_auc_score

from src.training.eye_dataset import DROWSY, _runs

TARGET_FPR = 0.05
EVENT_GRACE_S = 1.0


def hold(score: np.ndarray, found: np.ndarray) -> np.ndarray:
    out, last = score.copy(), 0.0
    for i in range(len(out)):
        if found[i]:
            last = out[i]
        else:
            out[i] = last
    return out


def scored(sessions: list[dict], scores: dict[str, np.ndarray]) -> tuple[np.ndarray, np.ndarray]:
    """Pooled (score, target) over face-found frames with a target."""
    s, y = [], []
    for ses in sessions:
        m = ses["found"] & ~np.isnan(ses["target"])
        s.append(scores[ses["session"]][m])
        y.append(ses["target"][m])
    return np.concatenate(s), np.concatenate(y)


def auc(sessions, scores) -> float:
    s, y = scored(sessions, scores)
    return float(roc_auc_score(y, s)) if len(np.unique(y)) == 2 else float("nan")


def threshold_at_fpr(sessions, scores, fpr: float = TARGET_FPR) -> float:
    s, y = scored(sessions, scores)
    return float(np.quantile(s[y == 0], 1 - fpr))


def person_metrics(sessions: list[dict], scores: dict[str, np.ndarray], thr: float) -> dict:
    s, y = scored(sessions, scores)
    out = {"frames": int(len(y)), "drowsy_frames": int(y.sum()),
           "auc": float(roc_auc_score(y, s)) if len(np.unique(y)) == 2 else None,
           "tpr": float((s[y == 1] > thr).mean()) if (y == 1).any() else None,
           "fpr": float((s[y == 0] > thr).mean()) if (y == 0).any() else None}
    alarms, awake_s, events, hits, delays = 0, 0.0, 0, 0, []
    for ses in sessions:
        t, sc = ses["t_ms"] / 1000, hold(scores[ses["session"]], ses["found"])
        on = sc > thr
        awake = ses["target"] == 0
        dt = np.diff(t, prepend=t[0])
        awake_s += float(dt[awake & (dt < 1)].sum())
        alarms += int((on[1:] & ~on[:-1] & awake[1:] & awake[:-1]).sum())
        for a, b in _runs(ses["label"]):
            if ses["label"][a] not in DROWSY:
                continue
            events += 1
            win = np.flatnonzero((t >= t[a]) & (t <= t[b - 1] + EVENT_GRACE_S) & on)
            if len(win):
                hits += 1
                delays.append(float(t[win[0]] - t[a]))
    out.update({"false_alerts_per_h": alarms / awake_s * 3600 if awake_s else None, "awake_min": awake_s / 60,
                "events": events, "event_recall": hits / events if events else None,
                "detect_s_median": float(np.median(delays)) if delays else None})
    return out


def lopo(sessions: list[dict], fit: Callable[[list[dict]], Callable[[dict], np.ndarray]]) -> dict:
    """fit(train_sessions) -> score_fn. Threshold from the training people's scores. Unit = person."""
    people = sorted({s["person"] for s in sessions})
    per, all_scores = {}, {}
    for p in people:
        train = [s for s in sessions if s["person"] != p]
        test = [s for s in sessions if s["person"] == p]
        score_fn = fit(train)
        tr_scores = {s["session"]: score_fn(s) for s in train}
        te_scores = {s["session"]: score_fn(s) for s in test}
        thr = threshold_at_fpr(train, tr_scores)
        per[p] = {"source": test[0]["source"], "threshold": thr, **person_metrics(test, te_scores, thr),
                  **getattr(score_fn, "info", {})}
        all_scores.update(te_scores)
    return {"per_person": per, "scores": all_scores}


def summary(sessions: list[dict], result: dict) -> dict:
    per, out = result["per_person"], {}
    for src in ["all", "own", "nthu"]:
        ps = [p for p, v in per.items() if src == "all" or v["source"] == src]
        ss = [s for s in sessions if s["person"] in ps]
        if not ss:
            out[src] = {"people": 0}
            continue
        def mean(k):
            v = [per[p][k] for p in ps if per[p][k] is not None]
            return round(float(np.mean(v)), 3) if v else None
        out[src] = {"people": len(ps), "auc_pooled": round(auc(ss, result["scores"]), 3), "auc_mean": mean("auc"),
                    "tpr": mean("tpr"), "fpr": mean("fpr"), "false_alerts_per_h": mean("false_alerts_per_h"),
                    "event_recall": mean("event_recall"), "detect_s_median": mean("detect_s_median")}
    return out
