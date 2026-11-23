"""Which per-frame inputs should the GRU get? (dev machine only)

    python -m lab.eval.eval_inputs --out data/processed/reports/inputs.json

Part 1, eye-openness measures (eyeBlink, EAR, ELA = eyelid angle), each minus the session baseline:
  - camera-angle sensitivity: |correlation with head pitch| on AWAKE frames, per person (own + NTHU). Lower is better:
    on awake frames the eyes should not "close" just because the head (or the camera view) tilts.
  - separability: per-person frame AUC, drowsy vs awake, NTHU only (own drowsy labels are not trusted, see b0 notes).
Part 2, input sets for a simple temporal model on NTHU, leave-one-person-out, same metrics as B0:
  A = the 15 current inputs; B = A + ELA L/R; C = A + eyeBlink velocity; D = A + both.
  Model: logistic regression on each input's current value + causal means over 2 s and 5 s. It stands in for the
  GRU only to rank input sets; it is not the product model.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from wakeguard.vision.features import ela_deg, pitch_rate
from lab.training.eye_dataset import load_all
from lab.training.eye_eval import lopo, summary

SETS = {"A": [], "B": ["ela"], "C": ["vel"], "D": ["ela", "vel"]}
WINDOWS_S = (2.0, 5.0)


def group(s: dict) -> str:
    """Calibration group: the NTHU (subject, scenario) shares the nonsleepyCombination baseline; own = the session."""
    return s["session"].rsplit("_", 1)[0] if s["source"] == "nthu" else s["session"]


def add_extras(sessions: list[dict]) -> None:
    """ELA and eyeBlink velocity per session; ELA baseline from the same calibration frames as the other inputs."""
    for s in sessions:
        f = s["found"]
        s["ela_raw"] = np.zeros((len(f), 2))
        s["ela_raw"][f] = ela_deg(s["lid"][f], *s["size"])
    base = {group(s): np.median(s["ela_raw"][s["calib"] & s["found"]], axis=0) for s in sessions if s["calib"].any()}
    for s in sessions:
        f = s["found"]
        ela = np.where(f[:, None], s["ela_raw"] - base[group(s)], 0.0)
        vel = pitch_rate(s["x"][:, :2].mean(axis=1), s["t_ms"], f)  # same finite difference as the pitch rate, per s
        s["ex"] = {"ela": ela, "vel": vel[:, None]}


def causal_mean(v: np.ndarray, t: np.ndarray, f: np.ndarray, w: float) -> np.ndarray:
    out = np.zeros_like(v)
    tf, vf = t[f], v[f]
    c = np.vstack([np.zeros((1, v.shape[1])), np.cumsum(vf, axis=0)])
    lo = np.searchsorted(tf, tf - w * 1000, side="left")
    hi = np.arange(1, len(tf) + 1)
    out[f] = (c[hi] - c[lo]) / (hi - lo)[:, None]
    return out


def design(s: dict, names: list[str]) -> np.ndarray:
    base = np.hstack([s["x"]] + [s["ex"][n] for n in names])
    return np.hstack([base] + [causal_mean(base, s["t_ms"], s["found"], w) for w in WINDOWS_S])


def make_fit(names: list[str]):
    def fit(train: list[dict]):
        X, y = [], []
        for s in train:
            m = s["found"] & ~np.isnan(s["target"])
            X.append(design(s, names)[m][::3])
            y.append(s["target"][m][::3])
        model = make_pipeline(StandardScaler(), LogisticRegression(max_iter=2000, class_weight="balanced", C=0.1))
        model.fit(np.vstack(X), np.concatenate(y))
        fn = lambda s: model.predict_proba(design(s, names))[:, 1]
        fn.info = {}
        return fn
    return fit


def part1(sessions: list[dict]) -> dict:
    out = {}
    for name, get, sign in [("eyeBlink", lambda s: s["x"][:, :2].mean(1), 1),
                            ("EAR", lambda s: s["x"][:, 8:10].mean(1), -1),
                            ("ELA", lambda s: s["ex"]["ela"].mean(1), -1)]:
        corr, aucs = {}, {}
        for p in sorted({s["person"] for s in sessions}):
            ss = [s for s in sessions if s["person"] == p]
            v = np.concatenate([get(s) for s in ss])
            pitch = np.concatenate([s["x"][:, 10] for s in ss])
            y = np.concatenate([s["target"] for s in ss])
            f = np.concatenate([s["found"] for s in ss])
            aw = f & (y == 0)
            corr[p] = round(float(abs(np.corrcoef(v[aw], pitch[aw])[0, 1])), 3)
            sc = f & ~np.isnan(y)
            if ss[0]["source"] == "nthu":
                aucs[p] = round(float(roc_auc_score(y[sc], sign * v[sc])), 3)
        own = [c for p, c in corr.items() if p.startswith("S")]
        nthu = [c for p, c in corr.items() if p.startswith("NTHU")]
        out[name] = {"abs_corr_pitch_awake_own_mean": round(float(np.mean(own)), 3),
                     "abs_corr_pitch_awake_nthu_mean": round(float(np.mean(nthu)), 3),
                     "nthu_frame_auc_mean": round(float(np.mean(list(aucs.values()))), 3),
                     "per_person_corr": corr, "nthu_auc": aucs}
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", type=Path)
    args = ap.parse_args()
    sessions = load_all()
    add_extras(sessions)
    report = {"part1_openness": part1(sessions), "part2_input_sets_nthu": {}}
    nthu = [s for s in sessions if s["source"] == "nthu"]
    for k, names in SETS.items():
        res = lopo(nthu, make_fit(names))
        sm = summary(nthu, res)["nthu"]
        sm["per_person_auc"] = {p: round(v["auc"], 3) for p, v in res["per_person"].items()}
        report["part2_input_sets_nthu"][k] = {"inputs": "15 current" + "".join(f" + {n}" for n in names), **sm}
    print(json.dumps(report, indent=1))
    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(report, indent=1), encoding="utf-8")


if __name__ == "__main__":
    main()
