import itertools
import sys
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).parent))
import ncap as N   # runs ncap's prints again (cheap), then reuse its data
from lab.training.train_v3 import folds_v3
fold_of = {}
for k, (tp, _) in enumerate(folds_v3(N.ss, 6)):
    for p in tp: fold_of[p] = k
AWG = N.AW
def stats(onset_fn, folds=None):
    n = 0; h = 0.0; r = {"n18_sleepy": [], "uta_drowsy": []}
    for g, v in N.groups.items():
        for s, z, e, aw in v:
            if folds is not None and fold_of[s["person"]] not in folds: continue
            on = onset_fn(s, z, e)
            if g in AWG:
                n += int((on & aw).sum())
                h += ((s["target"] == 0).sum() if g == "nthu_framed" else aw.sum()) / N.FPS / 3600
            elif g in r: r[g].append(on[aw].any())
    return n, h, {g: (np.mean(x) if x else np.nan) for g, x in r.items()}
C = {}
def l2(s, T=2.0, mode="p_0.3_0.7"):
    key = (id(s), mode)
    if key not in C: C[key] = N.runlen(N.closure(s, mode))
    return C[key] == int(T * N.FPS)
L1 = lambda W, ds, p: (lambda s, z, e: N.l1(e, s["found"], W, ds, p))
both = lambda W, ds, p: (lambda s, z, e: L1(W, ds, p)(s, z, e) | l2(s))
for name, fn in [("L1 120s/2.0/0.3", L1(120, 2.0, 0.3)), ("L2 nham>=2s", lambda s, z, e: l2(s)),
                 ("L3 nham>=3s", lambda s, z, e: l2(s, 3.0)), ("L1+L2", both(120, 2.0, 0.3))]:
    n, h, r = stats(fn)
    print(f"{name:18s} false {n} in {h:.1f} h = {n / h:.2f}/h  N18 sleepy {r['n18_sleepy']:.2f}  UTA drowsy {r['uta_drowsy']:.2f}  mean {np.nanmean(list(r.values())):.2f}")
# LOFO for the L1 choice: pick on 5 folds (FA/h <= 0.5, max mean TPR), score on the 6th, pool
grid = list(itertools.product([30, 60, 120], [1.0, 2.0, 3.0], [0.1, 0.2, 0.3, 0.5]))
cache = {}
for cfg in grid:
    for k in range(6): cache[cfg, k] = stats(L1(*cfg), {k})
tot_n = tot_h = 0; reach = {"n18_sleepy": [], "uta_drowsy": []}; picks = []
for k in range(6):
    best = None
    for cfg in grid:
        n = sum(cache[cfg, j][0] for j in range(6) if j != k); h = sum(cache[cfg, j][1] for j in range(6) if j != k)
        tp = np.nanmean([np.nanmean([cache[cfg, j][2][g] for j in range(6) if j != k]) for g in reach])
        if n / h <= 0.5 and (best is None or tp > best[0]): best = (tp, cfg)
    picks.append(best[1]); n, h, r = cache[best[1], k]; tot_n += n; tot_h += h
    for g in reach:
        if not np.isnan(r[g]): reach[g].append(r[g])
print("LOFO L1 picks", picks)
print(f"LOFO L1: false {tot_n} in {tot_h:.1f} h = {tot_n / tot_h:.2f}/h  N18 sleepy {np.mean(reach['n18_sleepy']):.2f}  UTA drowsy {np.mean(reach['uta_drowsy']):.2f}")
