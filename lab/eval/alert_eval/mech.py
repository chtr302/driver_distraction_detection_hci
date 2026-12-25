import sys
from pathlib import Path
import numpy as np
ROOT = Path.cwd(); sys.path.insert(0, str(ROOT))
from lab.training.eye_dataset import load_all
from wakeguard.vision.features import FEATURE_NAMES
from lab.training.train_v3 import add_v3_labels
from lab.eval.tune_operating_point import fold_scores
sys.path.insert(0, str(Path(__file__).parent))
from spam import sim, onsets, FPS, A, D

ss = [s for s in load_all(uta=True, nthu18=True, sust=True) if s["source"] != "own"]
add_v3_labels(ss); by = {s["session"]: s for s in ss}
seeds = [fold_scores(ROOT / f"runs/v3/C_s{k}", by) for k in range(3)]
Z = {k: np.mean([z[k] for z in seeds], 0) for k in set.intersection(*(set(z) for z in seeds))}
ib = FEATURE_NAMES.index("d_eyeBlinkLeft"), FEATURE_NAMES.index("d_eyeBlinkRight")
n_aw = 0; pre = []; hover = []; jump = []; blink_onset = []; ema_all = []
for k, z in Z.items():
    s = by[k]
    if s["source"] == "nthu" and s.get("label_kind", "frame") == "frame": aw = s["target"] == 0
    elif s["source"] == "nthu" and s["behavior"] == "nonsleepyCombination": aw = s["found"] & ~s["calib"]
    elif s["source"] == "sust" and s["level"] == "notdrowsy" and not s["is_calib"]: aw = np.ones(len(z), bool)
    elif s["source"] == "uta" and s["level"] == "alert": aw = ~s["calib"]
    else: continue
    n_aw += 1
    f = s["found"]; e = np.zeros(len(z)); cur = None
    for i in range(len(z)):
        if f[i]: cur = z[i] if cur is None else cur + A * (z[i] - cur)
        e[i] = cur if cur is not None else -9
    m = aw & f
    ema_all.append(e[m])
    w, _ = sim(z, f, {})
    bl = s["x"][:, list(ib)].mean(1)          # baseline-subtracted blink
    for i in onsets(w):
        if not aw[i]: continue
        lo = max(0, i - 10 * FPS)
        pre.append(np.median(e[lo:i]))           # EMA level over the 10 s before the warning
        hover.append(np.mean(e[lo:i] > D - 1))   # share of those 10 s within 1 logit of the threshold
        blink_onset.append(bl[max(0, i - 2 * FPS):i].max())  # largest blink in the 2 s before
    # blink response: awake frames where blink rises > 0.4 above baseline, z jump over next 0.5 s vs before
    on = np.flatnonzero(m[1:] & (bl[1:] > 0.4) & (bl[:-1] <= 0.4)) + 1
    for i in on:
        if i - 6 < 0 or i + 6 >= len(z): continue
        jump.append(e[i:i + 6].max() - e[i - 1])
E = np.concatenate(ema_all)
print("awake sessions", n_aw, " awake face frames", len(E))
print("EMA on awake frames: median %.2f, p90 %.2f, p99 %.2f, share > delta-1 %.3f, share > delta %.4f" %
      (np.median(E), np.percentile(E, 90), np.percentile(E, 99), np.mean(E > D - 1), np.mean(E > D)))
print("false warnings", len(pre), ": EMA median over 10 s before = %.2f (p25 %.2f), share of those 10 s above delta-1 = %.2f" %
      (np.median(pre), np.percentile(pre, 25), np.median(hover)))
print("blink > 0.4 above baseline in the 2 s before the false warning: %.2f" % np.mean(np.array(blink_onset) > 0.4))
j = np.array(jump)
print("blinks on awake frames", len(j), ": EMA rise in 0.5 s median %.2f, p90 %.2f, p99 %.2f" %
      (np.median(j), np.percentile(j, 90), np.percentile(j, 99)))
