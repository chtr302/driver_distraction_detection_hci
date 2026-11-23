"""Tank cooldown + slow, clamped, gated offset adaptation (Face ID-like refinement). Same metrics as spam.py."""
import sys
from pathlib import Path
import numpy as np
ROOT = Path.cwd(); sys.path.insert(0, str(ROOT))
from lab.training.eye_dataset import DROWSY, _runs, load_all
from lab.training.train_v3 import add_v3_labels
from lab.eval.tune_operating_point import fold_scores
FPS, A, D = 12, 0.12, 2.0

def sim(z, found, cool_s=0, tau_min=0, clamp=1.0):
    n = len(z); warn = np.zeros(n, bool); crit = np.zeros(n, bool)
    s = None; tank = 0.0; on = False; cool = 0; c = 0.0; m0 = None; calm = 0; hist = []
    eta = (1.0 / (tau_min * 60 * FPS)) if tau_min else 0.0
    for i in range(n):
        if found[i]:
            zi = z[i] - c
            s = zi if s is None else s + A * (zi - s)
            if eta:
                if m0 is None:
                    hist.append(z[i])
                    if len(hist) >= 30 * FPS: m0 = float(np.median(hist))
                # refine only while clearly awake for >= 10 s and no warning: never learns from a drowsy stretch
                calm = calm + 1 if (s < D - 2 and not on) else 0
                if m0 is not None and calm >= 10 * FPS:
                    c = float(np.clip(c + eta * np.sign(z[i] - c - m0), -clamp, clamp))
        drowsy = found[i] and s is not None and s > D
        tank = min(150.0, tank + 5) if drowsy else max(0.0, tank - 2)
        if on:
            on = tank >= 50
            if not on: cool = int(cool_s * FPS)
        else:
            if cool > 0: cool -= 1
            on = tank >= 50 and cool == 0
        warn[i] = on; crit[i] = tank >= 100
    return warn, crit

def rises(w):
    r = w.copy(); r[1:] &= ~w[:-1]; return r

ss = [s for s in load_all(uta=True, nthu18=True, sust=True) if s["source"] != "own"]
add_v3_labels(ss); by = {s["session"]: s for s in ss}
seeds = [fold_scores(ROOT / f"runs/v3/C_s{k}", by) for k in range(3)]
Z = {k: np.mean([z[k] for z in seeds], 0) for k in set.intersection(*(set(z) for z in seeds))}
for cfg in [dict(), dict(cool_s=30), dict(cool_s=60), dict(tau_min=5), dict(tau_min=2), dict(cool_s=30, tau_min=5), dict(cool_s=30, tau_min=2)]:
    fa = cr = 0; h = 0.0; ev = hit = r18 = n18 = rS = nS = 0
    for k, z in Z.items():
        s = by[k]; w, c = sim(z, s["found"], **cfg); rw, rc = rises(w), rises(c)
        if s["source"] == "nthu" and s.get("label_kind", "frame") == "frame":
            t = s["t_ms"] / 1000; dt = np.diff(t, prepend=t[0]); aw = s["target"] == 0
            fa += rw[aw].sum(); cr += rc[aw].sum(); h += dt[aw & (dt < 1)].sum() / 3600
            for i, j in _runs(s["label"]):
                if s["label"][i] in DROWSY:
                    ev += 1; hit += w[(t >= t[i]) & (t <= t[j - 1] + 1)].any()
        elif s["source"] == "nthu":
            ok = s["found"] & ~s["calib"]
            if not ok.any(): continue
            if s["behavior"] == "nonsleepyCombination": fa += rw.sum(); cr += rc.sum(); h += ok.sum() / FPS / 3600
            else: n18 += 1; r18 += w.any()
        elif s["source"] == "sust":
            if s["is_calib"] or not s["found"].any(): continue
            if s["level"] == "notdrowsy": fa += rw.sum(); cr += rc.sum(); h += len(z) / FPS / 3600
            else: nS += 1; rS += w.any()
        elif s["source"] == "uta" and s["level"] == "alert":
            t = s["t_ms"] / 1000; dt = np.diff(t, prepend=t[0]); ok = ~s["calib"]
            fa += rw[ok].sum(); cr += rc[ok].sum(); h += dt[ok & (dt < 1)].sum() / 3600
    print(f"{str(cfg):32s} vang sai/h {fa/h:5.2f}  do sai/h {cr/h:5.2f}  NTHU recall {hit/ev:.3f}  N18 {r18/n18:.3f}  SUST {rS/nS:.3f}  sens {np.mean([hit/ev, r18/n18, rS/nS]):.3f}", flush=True)
