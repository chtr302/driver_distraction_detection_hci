"""Can 60 s eye features tell alert from drowsy on the SAME person? (UTA-RLDD, dev machine only)

    python -m lab.eval.analyze_fatigue_windows data/processed/uta --out data/processed/reports/uta_fold1.json

Criteria, fixed on 2026-11-17 BEFORE the full fold-1 run was looked at:
  PASS if (a) pooled leave-one-person-out window AUC, alert vs drowsy, >= 0.70, and
          (b) for >= 9 of 12 people, the mean predicted probability of their drowsy windows is above that of
              their alert windows.
  CONFOUND flag if a brightness-only model also reaches AUC >= 0.70: the videos may differ in light, not state.
  PASS without CONFOUND → download and process UTA folds 2-5 (agreed plan: only if fold 1 separates).

Features per 60 s window (30 s stride), relative to the person's own baseline = median eyeBlink over the first
60 s of their alert video (those 60 s are calibration and are not scored, as at trip start in the product):
  perclos (share of frames with eyeBlink > baseline + 0.25), blink rate per minute, mean closure duration (s),
  share of closures longer than 0.5 s, mean eyeBlink above baseline, head pitch std (deg), face found ratio.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

WIN_S, STEP_S, CALIB_S, DELTA = 60, 30, 60, 0.25
FEATURES = ["perclos", "blink_rate", "closure_s", "long_share", "blink_rel", "pitch_std", "face_ratio"]
COLS = ["t_ms", "face_found", "label", "brightness", "bs_eyeBlinkLeft", "bs_eyeBlinkRight", "tf_r2c1", "tf_r2c2"]


def closures(closed: np.ndarray, t: np.ndarray) -> list[float]:
    """Durations (s) of runs of closed frames."""
    out, start = [], None
    for i, c in enumerate(closed):
        if c and start is None:
            start = i
        elif not c and start is not None:
            out.append((t[i - 1] - t[start]) / 1000 + 1 / 12)
            start = None
    if start is not None:
        out.append((t[-1] - t[start]) / 1000 + 1 / 12)
    return out


def windows(d: pd.DataFrame, base: float, skip_s: float) -> list[dict]:
    t = d.t_ms.to_numpy()
    blink = ((d.bs_eyeBlinkLeft + d.bs_eyeBlinkRight) / 2).to_numpy()
    face = d.face_found.to_numpy() == 1
    pitch = np.degrees(np.arctan2(d.tf_r2c1.to_numpy(), d.tf_r2c2.to_numpy()))
    rows = []
    for w0 in np.arange(skip_s * 1000, t[-1] - WIN_S * 1000 + 1, STEP_S * 1000):
        m = (t >= w0) & (t < w0 + WIN_S * 1000)
        mf = m & face
        if mf.sum() < 0.5 * m.sum() or m.sum() < 100:
            continue
        closed = blink[mf] > base + DELTA
        runs = closures(closed, t[mf])
        rows.append({"perclos": closed.mean(), "blink_rate": len(runs) / (WIN_S / 60),
                     "closure_s": float(np.mean(runs)) if runs else 0.0,
                     "long_share": float(np.mean([r > 0.5 for r in runs])) if runs else 0.0,
                     "blink_rel": float(blink[mf].mean() - base), "pitch_std": float(np.nanstd(pitch[mf])),
                     "face_ratio": float(face[m].mean()), "brightness": float(d.brightness[m].mean())})
    return rows


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("src", type=Path)
    ap.add_argument("--out", type=Path)
    args = ap.parse_args()

    rows = []
    for person in sorted(p for p in args.src.iterdir() if p.is_dir()):
        files = {f.stem.split("_", 1)[1]: f for f in person.glob("*.csv")}
        if "alert" not in files:
            continue
        alert = pd.read_csv(files["alert"], usecols=COLS)
        calib = alert[(alert.t_ms < CALIB_S * 1000) & (alert.face_found == 1)]
        base = float(((calib.bs_eyeBlinkLeft + calib.bs_eyeBlinkRight) / 2).median())
        for level, f in files.items():
            d = alert if level == "alert" else pd.read_csv(f, usecols=COLS)
            for w in windows(d, base, CALIB_S if level == "alert" else 0):
                rows.append({"person": person.name, "level": level, "baseline": base, **w})
    df = pd.DataFrame(rows)
    people = sorted(df.person.unique())
    bi = df[df.level.isin(["alert", "drowsy"])].copy()
    bi["y"] = (bi.level == "drowsy").astype(int)

    def lopo(cols: list[str], data: pd.DataFrame) -> np.ndarray:
        p = np.full(len(data), np.nan)
        for person in people:
            tr, te = data.person != person, data.person == person
            if data[tr].y.nunique() < 2 or te.sum() == 0:
                continue
            model = make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000, class_weight="balanced"))
            model.fit(data.loc[tr, cols], data.loc[tr, "y"])
            p[te.to_numpy()] = model.predict_proba(data.loc[te, cols])[:, 1]
        return p

    bi["p"] = lopo(FEATURES, bi)
    bi["p_bright"] = lopo(["brightness"], bi)
    ok = bi.p.notna()
    auc = roc_auc_score(bi.y[ok], bi.p[ok])
    auc_bright = roc_auc_score(bi.y[ok], bi.p_bright[ok])
    per = bi.groupby(["person", "level"]).p.mean().unstack()
    wins = int((per["drowsy"] > per["alert"]).sum())
    per_auc = {p: (roc_auc_score(g.y, g.p) if g.y.nunique() == 2 else None) for p, g in bi.groupby("person")}
    passed, confound = auc >= 0.70 and wins >= int(np.ceil(0.75 * len(per))), auc_bright >= 0.70
    means = df.groupby("level")[FEATURES + ["brightness"]].median().round(3)
    report = {"people": people, "windows": int(len(df)), "windows_per_level": df.level.value_counts().to_dict(),
              "auc_pooled": round(float(auc), 3), "auc_brightness_only": round(float(auc_bright), 3),
              "people_drowsy_above_alert": f"{wins}/{len(per)}",
              "per_person": {p: {"alert": round(float(per.loc[p, "alert"]), 3), "drowsy": round(float(per.loc[p, "drowsy"]), 3),
                                 "auc": None if per_auc[p] is None else round(float(per_auc[p]), 3)} for p in per.index},
              "feature_medians_by_level": means.to_dict(orient="index"),
              "baseline_eyeblink": df.groupby("person").baseline.first().round(3).to_dict(),
              "pass": bool(passed), "confound": bool(confound)}
    print(json.dumps(report, indent=2, ensure_ascii=False))
    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")


if __name__ == "__main__":
    main()
