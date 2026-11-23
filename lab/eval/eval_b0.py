"""B0: per-person eyeBlink rule, leave-one-person-out over own (9) + NTHU (4) people (dev machine only).

    python -m lab.eval.eval_b0 --out data/processed/reports/b0.json

Score per frame = causal mean, over the last W seconds of face-found frames, of
clip(mean eyeBlink L/R - the person's baseline, 0, 1). W in WINDOWS is chosen on the 12 training people
(pooled AUC), and so is the scaling: abs = raw difference, rel = difference / (1 - baseline); the alert threshold is the training people's awake 95th percentile (5% false-positive rate).
This is the floor the GRU has to beat (docs/design/pipeline-gru.md, order of work 2026-11-19).
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from lab.training.eye_dataset import load_all
from lab.training.eye_eval import auc, lopo, summary

WINDOWS = [0.0, 0.5, 1.0, 2.0, 3.0, 5.0, 10.0]
NORMS = ["abs", "rel"]  # rel: divide by the headroom 1 - baseline (added 2026-11-19 after the first run, see report)


def b0_score(ses: dict, window_s: float, norm: str = "abs") -> np.ndarray:
    e = ses["x"][:, :2].mean(axis=1)
    if norm == "rel":
        e = e / max(1 - float(ses["base"][:2].mean()), 0.05)
    e = np.clip(e, 0, 1)
    f, t = ses["found"], ses["t_ms"]
    out = np.zeros(len(e))
    if window_s <= 0:
        out[f] = e[f]
        return out
    tf, ef = t[f], e[f]
    c = np.concatenate([[0.0], np.cumsum(ef)])
    lo = np.searchsorted(tf, tf - window_s * 1000, side="left")
    hi = np.arange(1, len(tf) + 1)
    out[f] = (c[hi] - c[lo]) / (hi - lo)
    return out


def fit_b0(train: list[dict]):
    aucs = {(w, n): auc(train, {s["session"]: b0_score(s, w, n) for s in train}) for w in WINDOWS for n in NORMS}
    w, n = max(aucs, key=aucs.get)
    fn = lambda ses: b0_score(ses, w, n)
    fn.info = {"window_s": w, "norm": n}
    return fn


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", type=Path)
    args = ap.parse_args()
    sessions = load_all()
    res = lopo(sessions, fit_b0)
    report = {"model": "B0", "summary": summary(sessions, res),
              "per_person": {p: {k: (round(v, 3) if isinstance(v, float) else v) for k, v in d.items()}
                             for p, d in res["per_person"].items()}}
    print(json.dumps(report, indent=1))
    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(report, indent=1), encoding="utf-8")


if __name__ == "__main__":
    main()
