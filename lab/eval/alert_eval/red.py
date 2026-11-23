"""Red options on out-of-fold data: tank 100 (now), slower tank above 50, closure rule (eyes closed >= T s)."""
import sys
from pathlib import Path
import numpy as np
ROOT = Path.cwd(); sys.path.insert(0, str(ROOT))
from lab.training.eye_dataset import DROWSY, _runs, load_all
from wakeguard.vision.features import RAW_NAMES
from lab.training.train_v3 import add_v3_labels
from lab.eval.tune_operating_point import fold_scores
FPS, A, D = 12, 0.12, 2.0

def tank_red(z, f, inc_hi):
    s = None; tank = 0.0; out = np.zeros(len(z), bool)
    for i in range(len(z)):
        if f[i]: s = z[i] if s is None else s + A * (z[i] - s)
        if f[i] and s is not None and s > D: tank = min(150.0, tank + (5 if tank < 50 else inc_hi))
        else: tank = max(0.0, tank - 2)
        out[i] = tank >= 100
    return out

def closure_red(raw, f, thr, secs):
    closed = f & (raw[:, 0] > thr) & (raw[:, 1] > thr)
    run = np.zeros(len(closed), int)
    for i in range(len(closed)): run[i] = run[i - 1] + 1 if closed[i] and i else int(closed[i])
    return run >= int(secs * FPS)

def rises(w):
    r = w.copy(); r[1:] &= ~w[:-1]; return r

ss = [s for s in load_all(uta=True, nthu18=True, sust=True) if s["source"] != "own"]
add_v3_labels(ss); by = {s["session"]: s for s in ss}
s0 = next(iter(by.values())); print("raw shape", s0["raw"].shape, "blend shape", s0["blend"].shape)
seeds = [fold_scores(ROOT / f"runs/v3/C_s{k}", by) for k in range(3)]
Z = {k: np.mean([z[k] for z in seeds], 0) for k in set.intersection(*(set(z) for z in seeds))}
ib = [RAW_NAMES.index("eyeBlinkLeft"), RAW_NAMES.index("eyeBlinkRight")]
opts = {"tank100 (nay)": lambda s, z: tank_red(z, s["found"], 5),
        "tank, 50->100 cham (inc 1)": lambda s, z: tank_red(z, s["found"], 1),
        "nham >=1.5s (blink>0.5)": lambda s, z: closure_red(s["raw"][:, ib], s["found"], 0.5, 1.5),
        "nham >=1.5s (blink>0.6)": lambda s, z: closure_red(s["raw"][:, ib], s["found"], 0.6, 1.5),
        "nham >=2.0s (blink>0.5)": lambda s, z: closure_red(s["raw"][:, ib], s["found"], 0.5, 2.0)}
for name, fn in opts.items():
    fa = 0; h = 0.0; ev = hit = r18 = n18 = rS = nS = 0
    for k, z in Z.items():
        s = by[k]; r = fn(s, z); rr = rises(r)
        if s["source"] == "nthu" and s.get("label_kind", "frame") == "frame":
            t = s["t_ms"] / 1000; dt = np.diff(t, prepend=t[0]); aw = s["target"] == 0
            fa += rr[aw].sum(); h += dt[aw & (dt < 1)].sum() / 3600
            for i, j in _runs(s["label"]):
                if s["label"][i] in DROWSY: ev += 1; hit += r[(t >= t[i]) & (t <= t[j - 1] + 1)].any()
        elif s["source"] == "nthu":
            ok = s["found"] & ~s["calib"]
            if not ok.any(): continue
            if s["behavior"] == "nonsleepyCombination": fa += rr.sum(); h += ok.sum() / FPS / 3600
            else: n18 += 1; r18 += r.any()
        elif s["source"] == "sust":
            if s["is_calib"] or not s["found"].any(): continue
            if s["level"] == "notdrowsy": fa += rr.sum(); h += len(z) / FPS / 3600
            else: nS += 1; rS += r.any()
        elif s["source"] == "uta" and s["level"] == "alert":
            t = s["t_ms"] / 1000; dt = np.diff(t, prepend=t[0]); ok = ~s["calib"]
            fa += rr[ok].sum(); h += dt[ok & (dt < 1)].sum() / 3600
    print(f"{name:28s} do sai/h {fa/h:5.2f}  NTHU su kien toi do {hit/ev:.3f}  N18 sleepy toi do {r18/n18:.3f}  SUST drowsy toi do {rS/nS:.3f}", flush=True)
