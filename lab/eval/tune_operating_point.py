"""Choose the alarm operating point for GRU v3 from saved out-of-fold scores (dev machine, no training).

    python -m lab.eval.tune_operating_point runs/v3 --out runs/v3/operating_point.json

Why: every v3 arm ranks well (NTHU-18 sequence AUC 0.95-0.99) but warns 15-90 times per hour on awake data
(pipeline-gru.md, "4 arms x 3 seeds"). The ranking is fixed by training; the alarm is a rule on top of it.
Input: runs/v3/{ARM}_s{seed}/fold{k}_pred.npz (test-fold logits) and report.json (each fold's threshold).
Score per frame: z = episode logit - driver offset - the fold's own threshold, so every fold model is on one scale.
Rule (what the runtime would run, per frame at 12 fps):
  s_t = EMA of z over face frames (alpha; 1 = no smoothing); drowsy_t = face and s_t > delta;
  tank += inc if drowsy else -dec, clipped to [0, MAX_SCORE]; warning at THRESHOLD_LV1 (50), critical at
  THRESHOLD_LV2 (100). The levels themselves stay fixed (safety thresholds); only alpha, delta, inc, dec move.
Optional: mean of z over the 3 seeds (ensemble; 3 ONNX calls per frame at runtime).
Metrics (same definitions as lab/training/train_v3.evaluate):
  sensitivity = mean of NTHU framed event recall, NTHU-18 sleepy+slowBlink sequences reaching warning, SUST drowsy
    clips reaching warning;
  false warnings per hour on awake data = warning rising edges over the awake hours of NTHU framed (awake frames),
    NTHU-18 nonsleepy sequences, SUST not-drowsy clips and UTA alert videos, pooled.
Selection: for each false-warning budget, the rule with the highest sensitivity within budget. Reported honestly by
leave-one-fold-out: the rule is chosen on 5 outer folds and scored on the 6th (fold = person-disjoint test set).
"""
from __future__ import annotations

import argparse
import itertools
import json
from pathlib import Path

import numpy as np

from wakeguard.config import MAX_SCORE, THRESHOLD_LV1, THRESHOLD_LV2
from lab.training.eye_dataset import DROWSY, _runs, load_all
from lab.training.train_v3 import add_v3_labels, folds_v3, offsets

ALPHAS = [1.0, 0.5, 0.25, 0.12, 0.06]
DELTAS = [-1.0, -0.5, 0.0, 0.5, 1.0, 1.5, 2.0, 2.5, 3.0, 4.0, 5.0]
TANKS = [(5, 2), (5, 3), (5, 4), (5, 5), (4, 4), (3, 3)]  # (inc, dec); inc >= 3 so the tank can still fill
BUDGETS = [2.0, 4.0, 6.0, 10.0]
GRID = list(itertools.product(ALPHAS, DELTAS, TANKS))


def fold_scores(run: Path, sessions_by_id: dict, n_folds: int = 6) -> dict[str, np.ndarray]:
    """session -> z (episode logit - offset - fold threshold) on its test fold."""
    rep = json.loads((run / "report.json").read_text())
    thr = {r["fold"]: r["threshold_offset_logit"] for r in rep["folds"]}
    out = {}
    for k in range(n_folds):
        npz = np.load(run / f"fold{k}_pred.npz")
        p = {key: npz[key].astype(np.float32) for key in npz.files}
        test_s = [sessions_by_id[key] for key in p if key in sessions_by_id]
        off = offsets(test_s, p)
        for s in test_s:
            out[s["session"]] = p[s["session"]][0] - off[s["session"]] - thr[k]
    return out


def run_grid(z: np.ndarray, found: np.ndarray) -> np.ndarray:
    """(T,) score -> (T, G) tank level for every rule in GRID."""
    al = np.array([g[0] for g in GRID], np.float32)
    de = np.array([g[1] for g in GRID], np.float32)
    inc = np.array([g[2][0] for g in GRID], np.float32)
    dec = np.array([g[2][1] for g in GRID], np.float32)
    s = np.zeros(len(GRID), np.float32)
    lv = np.zeros(len(GRID), np.float32)
    out = np.empty((len(z), len(GRID)), np.float32)
    started = False
    for i in range(len(z)):
        if found[i]:
            s = z[i] * np.ones_like(s) if not started else s + al * (z[i] - s)
            started = True
            lv = np.where(s > de, np.minimum(MAX_SCORE, lv + inc), np.maximum(0.0, lv - dec))
        else:
            lv = np.maximum(0.0, lv - dec)
        out[i] = lv
    return out


def rises(warn: np.ndarray) -> np.ndarray:
    """(T, G) bool -> (T, G) bool rising edges (first frame counts)."""
    r = warn.copy()
    r[1:] &= ~warn[:-1]
    return r


def session_stats(s: dict, lv: np.ndarray) -> dict:
    """Per-session counts for every rule (arrays of length G)."""
    warn = lv >= THRESHOLD_LV1
    st = {"kind": None}
    if s["source"] == "nthu" and s.get("label_kind", "frame") == "frame":
        t = s["t_ms"] / 1000
        dt = np.diff(t, prepend=t[0])
        awake = s["target"] == 0
        r = rises(warn)
        st.update(kind="framed", fa=r[awake].sum(0), awake_h=float(dt[awake & (dt < 1)].sum()) / 3600)
        hits, n_ev, delays = np.zeros(len(GRID)), 0, []
        for i, j in _runs(s["label"]):
            if s["label"][i] not in DROWSY:
                continue
            n_ev += 1
            w = (t >= t[i]) & (t <= t[j - 1] + 1.0)
            hit = warn[w].any(0)
            hits += hit
            first = np.where(hit, np.argmax(warn[w], 0), -1)
            delays.append(np.where(hit, t[np.flatnonzero(w)][np.maximum(first, 0)] - t[i], np.nan))
        st.update(hits=hits, events=n_ev, delays=np.array(delays) if delays else np.zeros((0, len(GRID))))
    elif s["source"] == "nthu":
        ok = s["found"] & ~s["calib"]
        if not ok.any():
            return st
        reach = warn.any(0)
        if s["behavior"] == "nonsleepyCombination":
            st.update(kind="nthu18_awake", fa=rises(warn).sum(0), awake_h=ok.sum() / 12 / 3600)
        else:
            st.update(kind="nthu18_sleepy", reach=reach)
    elif s["source"] == "sust":
        if s["is_calib"] or not s["found"].any():
            return st
        if s["level"] == "notdrowsy":
            st.update(kind="sust_awake", fa=rises(warn).sum(0), awake_h=len(lv) / 12 / 3600)
        else:
            st.update(kind="sust_drowsy", reach=warn.any(0))
    elif s["source"] == "uta" and s["level"] == "alert":
        t = s["t_ms"] / 1000
        dt = np.diff(t, prepend=t[0])
        ok = ~s["calib"]
        st.update(kind="uta_awake", fa=rises(warn)[ok].sum(0), awake_h=float(dt[ok & (dt < 1)].sum()) / 3600)
    st["crit"] = (lv >= THRESHOLD_LV2).any(0)
    return st


def aggregate(stats: list[dict]) -> dict[str, np.ndarray]:
    """Per-rule metrics (arrays of length G) from session stats."""
    by = {}
    for st in stats:
        by.setdefault(st["kind"], []).append(st)
    g = len(GRID)
    out = {}
    fr = by.get("framed", [])
    ev = sum(st["events"] for st in fr)
    out["framed_recall"] = sum(st["hits"] for st in fr) / ev if ev else np.full(g, np.nan)
    d = np.concatenate([st["delays"] for st in fr]) if fr else np.zeros((0, g))
    out["framed_delay_s"] = np.nanmedian(d, 0) if len(d) else np.full(g, np.nan)
    for kind in ("nthu18_sleepy", "sust_drowsy"):
        lst = by.get(kind, [])
        out[kind + "_reach"] = np.mean([st["reach"] for st in lst], 0) if lst else np.full(g, np.nan)
    fa_tot, h_tot = np.zeros(g), 0.0
    for kind in ("framed", "nthu18_awake", "sust_awake", "uta_awake"):
        lst = by.get(kind, [])
        fa = sum(st["fa"] for st in lst) if lst else np.zeros(g)
        h = sum(st["awake_h"] for st in lst)
        out[kind + "_fa_per_h"] = fa / h if h else np.full(g, np.nan)
        fa_tot, h_tot = fa_tot + fa, h_tot + h
    out["fa_per_h"] = fa_tot / h_tot
    out["awake_hours"] = np.full(g, h_tot)
    out["sensitivity"] = np.nanmean([out["framed_recall"], out["nthu18_sleepy_reach"], out["sust_drowsy_reach"]], 0)
    return out


def pick(m: dict, budget: float) -> int | None:
    ok = np.flatnonzero(m["fa_per_h"] <= budget)
    return int(ok[np.argmax(m["sensitivity"][ok])]) if len(ok) else None


def row(m: dict, i: int) -> dict:
    return {k: round(float(v[i]), 3) for k, v in m.items()}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("runs", type=Path)
    ap.add_argument("--arms", nargs="+", default=["A", "B", "C", "D"])
    ap.add_argument("--seeds", type=int, default=3)
    ap.add_argument("--out", type=Path)
    a = ap.parse_args()
    sessions = [s for s in load_all(uta=True, nthu18=True, sust=True) if s["source"] != "own"]
    add_v3_labels(sessions)
    by_id = {s["session"]: s for s in sessions}
    fold_of = {}
    for k, (test_p, _) in enumerate(folds_v3(sessions, 6)):
        for p in test_p:
            fold_of[p] = k
    report = {"grid": {"alpha": ALPHAS, "delta": DELTAS, "tank_inc_dec": TANKS}, "configs": {}}
    for arm in a.arms:
        seeds = [fold_scores(a.runs / f"{arm}_s{s}", by_id) for s in range(a.seeds)]
        configs = {f"{arm}_s{s}": z for s, z in enumerate(seeds)}
        common = set.intersection(*(set(z) for z in seeds))
        configs[f"{arm}_ens{a.seeds}"] = {k: np.mean([z[k] for z in seeds], 0) for k in common}
        for name, z in configs.items():
            per_fold = {k: [] for k in range(6)}
            for key, zz in z.items():
                s = by_id[key]
                st = session_stats(s, run_grid(zz, s["found"]))
                if st["kind"]:
                    per_fold[fold_of[s["person"]]].append(st)
            all_m = aggregate([st for v in per_fold.values() for st in v])
            res = {"pooled_by_budget": {}, "lofo_by_budget": {}}
            for b in BUDGETS:
                i = pick(all_m, b)
                res["pooled_by_budget"][str(b)] = None if i is None else {"rule": GRID[i], **row(all_m, i)}
                # honest: choose on 5 folds, score the held fold; pool the held-fold stats
                held = []
                for k in range(6):
                    fit = aggregate([st for kk, v in per_fold.items() if kk != k for st in v])
                    j = pick(fit, b)
                    if j is not None:
                        held.extend((j, st) for st in per_fold[k])
                if held:
                    # score each held session under the rule its own fold chose
                    stats_sel = []
                    for j, st in held:
                        one = {key: (val[j:j + 1] if isinstance(val, np.ndarray) and val.ndim == 1 and len(val) == len(GRID)
                                     else val[:, j:j + 1] if isinstance(val, np.ndarray) and val.ndim == 2 else val)
                               for key, val in st.items()}
                        stats_sel.append(one)
                    hm = aggregate_one(stats_sel)
                    res["lofo_by_budget"][str(b)] = {k: round(float(v), 3) for k, v in hm.items()}
            report["configs"][name] = res
            p4 = res["pooled_by_budget"]["4.0"]
            l4 = res["lofo_by_budget"].get("4.0", {})
            print(f"{name:8s} budget 4/h  pooled: {p4 and (p4['rule'], p4['sensitivity'], p4['fa_per_h'])}  "
                  f"LOFO: sens {l4.get('sensitivity')} fa/h {l4.get('fa_per_h')}", flush=True)
    if a.out:
        a.out.write_text(json.dumps(report, indent=1, default=str), encoding="utf-8")


def aggregate_one(stats: list[dict]) -> dict:
    """aggregate() for stats already reduced to one rule each (length-1 arrays)."""
    global GRID
    saved, GRID = GRID, GRID[:1]
    try:
        m = aggregate(stats)
    finally:
        GRID = saved
    return {k: v[0] for k, v in m.items()}


if __name__ == "__main__":
    main()
