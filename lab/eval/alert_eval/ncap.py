"""Euro NCAP-shaped alert layers on out-of-fold data (C ensemble).
L1 drowsiness (state, minutes): share of the last W s with EMA(z) > ds >= p; then 5 min refractory. Target 0.5 FA/h, TPR >= 40%.
L2 microsleep: continuous eye closure >= T s (T in [1, 2]). Target 0.01 FA/h. L3 sleep: closure >= 3 s, 0.005 FA/h.
Sources: Euro NCAP Driver Engagement v1.1 (2025) 1.3.2-1.3.5, SD-201 v1.1 indicative values; EU 2021/1341 (sens > 40%)."""
import itertools
import sys
from pathlib import Path
import numpy as np
ROOT = Path.cwd(); sys.path.insert(0, str(ROOT))
from lab.training.eye_dataset import _runs, load_all
from lab.training.train_v3 import add_v3_labels
from lab.eval.tune_operating_point import fold_scores
FPS, A = 12, 0.12

def ema(z, f):
    e = np.full(len(z), -9.0); cur = None
    for i in range(len(z)):
        if f[i]: cur = z[i] if cur is None else cur + A * (z[i] - cur)
        if cur is not None: e[i] = cur
    return e

def l1(e, f, W, ds, p, refr=300):
    hot = (f & (e > ds)).astype(float); fc = f.astype(float)
    n = W * FPS
    ch, cf = np.concatenate([[0], np.cumsum(hot)]), np.concatenate([[0], np.cumsum(fc)])
    i = np.arange(len(e)); lo = np.maximum(0, i + 1 - n)
    frac = (ch[i + 1] - ch[lo]) / np.maximum(cf[i + 1] - cf[lo], 1)
    full = (cf[i + 1] - cf[lo]) >= 0.5 * n          # at least half the window with a face
    trig = (frac >= p) & full
    out = np.zeros(len(e), bool); nxt = 0
    for k in np.flatnonzero(trig):
        if k >= nxt: out[k] = True; nxt = k + refr * FPS
    return out                                        # warning onsets

def closure(s, mode):
    raw, b = s["raw"], s["base"]
    if mode == "abs0.5": c = (raw[:, 0] > 0.5) & (raw[:, 1] > 0.5)
    else:  # personal: blink above own baseline and EAR well below own baseline
        db, er = float(mode.split("_")[1]), float(mode.split("_")[2])
        c = (raw[:, 0] > b[0] + db) & (raw[:, 1] > b[1] + db) & (raw[:, 8] < er * b[8]) & (raw[:, 9] < er * b[9])
    return c & s["found"]

def runlen(c):
    r = np.zeros(len(c), int)
    for i in range(len(c)): r[i] = (r[i - 1] + 1) if (c[i] and i) else int(c[i])
    return r

ss = [s for s in load_all(uta=True, nthu18=True, sust=True) if s["source"] != "own"]
add_v3_labels(ss); by = {s["session"]: s for s in ss}
seeds = [fold_scores(ROOT / f"runs/v3/C_s{k}", by) for k in range(3)]
Z = {k: np.mean([z[k] for z in seeds], 0) for k in set.intersection(*(set(z) for z in seeds))}
groups = {}
for k, z in Z.items():
    s = by[k]
    if s["source"] == "nthu" and s.get("label_kind", "frame") == "frame": g, aw = "nthu_framed", s["target"] == 0
    elif s["source"] == "nthu":
        ok = s["found"] & ~s["calib"]
        g, aw = ("n18_awake", ok) if s["behavior"] == "nonsleepyCombination" else ("n18_sleepy", ok)
    elif s["source"] == "sust":
        if s["is_calib"]: continue
        g, aw = ("sust_awake", np.ones(len(z), bool)) if s["level"] == "notdrowsy" else ("sust_drowsy", np.ones(len(z), bool))
    elif s["source"] == "uta":
        if s["level"] == "low_vigilant": continue
        g, aw = ("uta_awake", ~s["calib"]) if s["level"] == "alert" else ("uta_drowsy", ~s["calib"])
    else: continue
    groups.setdefault(g, []).append((s, z, ema(z, s["found"]), aw))
AW = ["nthu_framed", "n18_awake", "sust_awake", "uta_awake"]
hours = sum((aw.sum() if g != "nthu_framed" else (s["target"] == 0).sum()) for g in AW for s, z, e, aw in groups[g]) / FPS / 3600
print("awake hours", round(hours, 2), {g: len(v) for g, v in groups.items()})
print("uta_drowsy minutes median", np.median([len(z) for s, z, e, aw in groups["uta_drowsy"]]) / FPS / 60)

def fa_rate(onset_fn):
    n = 0
    for g in AW:
        for s, z, e, aw in groups[g]:
            on = onset_fn(s, z, e); n += int((on & aw).sum())
    return n / hours

def reach(g, fn):
    v = groups[g]; return np.mean([fn(s, z, e)[aw].any() for s, z, e, aw in v]) if v else float("nan")

print("\n== L1 drowsiness (state) ==")
rows = []
for W, ds, p in itertools.product([30, 60, 120], [1.0, 2.0, 3.0], [0.1, 0.2, 0.3, 0.5]):
    fn = lambda s, z, e: l1(e, s["found"], W, ds, p)
    rows.append((W, ds, p, fa_rate(fn), reach("n18_sleepy", fn), reach("uta_drowsy", fn)))
cur = lambda s, z, e: l1(e, s["found"], 1, 2.0, 0.83, refr=0)  # ~ today's tank: 10 of 12 frames over delta
print("today-like (1 s, ds 2.0, no refractory): FA/h %.2f  N18 sleepy %.2f  UTA drowsy %.2f" % (fa_rate(cur), reach("n18_sleepy", cur), reach("uta_drowsy", cur)))
for r in sorted(rows, key=lambda r: r[3]):
    if r[3] <= 1.0: print("W %3ds ds %.1f p %.1f  FA/h %.2f  N18 sleepy %.2f  UTA drowsy %.2f  mean %.2f" % (*r, (r[4] + r[5]) / 2))

print("\n== L2/L3 eye closure ==")
for mode in ["abs0.5", "p_0.3_0.7", "p_0.4_0.6", "p_0.5_0.5"]:
    C = {id(s): runlen(closure(s, mode)) for g in groups for s, z, e, aw in groups[g]}
    for T in [1.0, 1.5, 2.0, 3.0]:
        n = int(T * FPS)
        fn = lambda s, z, e: (C[id(s)] == n)          # onset of a closure reaching T
        ev = hit = 0
        for s, z, e, aw in groups["nthu_framed"]:
            t = s["t_ms"] / 1000; on = C[id(s)] >= n
            for i, j in _runs(s["label"]):
                if s["label"][i] == "eyes_closed" and t[j - 1] - t[i] >= T:
                    ev += 1; hit += on[i:j + 6].any()
        print(f"{mode:10s} T {T:.1f}s  FA/h {fa_rate(fn):6.3f}  NTHU eyes_closed>=T events hit {hit}/{ev} = {hit / max(ev, 1):.2f}  "
              f"N18 sleepy {reach('n18_sleepy', fn):.2f}  UTA drowsy {reach('uta_drowsy', fn):.2f}", flush=True)
