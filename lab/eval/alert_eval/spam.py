"""Re-warning ('spam') analysis of the final rule (C ensemble, alpha 0.12, delta 2.0, tank +5/-2) and alternatives.
Out-of-fold scores only (runs/v3/C_s{0,1,2}). Dev machine, no training."""
import sys
from pathlib import Path

import numpy as np

ROOT = Path.cwd()
sys.path.insert(0, str(ROOT))
from lab.training.eye_dataset import DROWSY, _runs, load_all  # noqa: E402
from lab.training.train_v3 import add_v3_labels  # noqa: E402
from lab.eval.tune_operating_point import fold_scores  # noqa: E402

FPS, A, D = 12, 0.12, 2.0


def sim(z, found, rule):
    """-> warn (bool), crit (bool) per frame for one rule."""
    n = len(z)
    warn = np.zeros(n, bool)
    crit = np.zeros(n, bool)
    s, tank, on, cool, calm = None, 0.0, False, 0, 0
    for i in range(n):
        if found[i]:
            s = z[i] if s is None else s + A * (z[i] - s)
        drowsy = found[i] and s is not None and s > D
        dec = 2.0
        if rule.get("fastdrain") and s is not None and found[i] and s < D:
            dec = 2.0 + 4.0 * min(1.0, (D - s) / 2.0)
        tank = min(150.0, tank + 5) if drowsy else max(0.0, tank - dec)
        clear = found[i] and s is not None and s < D - rule.get("clear_margin", 1.0)
        calm = calm + 1 if clear else 0
        if rule.get("reset_s") and on and calm >= rule["reset_s"] * FPS:
            tank = 0.0
        off_at = rule.get("off_at", 50)
        if on:
            on = tank >= off_at
            if not on:
                cool = int(rule.get("cool_s", 0) * FPS)
        else:
            if cool > 0:
                cool -= 1
            on = tank >= 50 and cool == 0
        warn[i] = on
        crit[i] = tank >= 100
    return warn, crit


def onsets(w):
    r = w.copy()
    r[1:] &= ~w[:-1]
    return np.flatnonzero(r)


RULES = {
    "R0 hien tai": {},
    "R1 tat o 20": {"off_at": 20},
    "R2 nghi 30s": {"cool_s": 30},
    "R3 reset khi tinh 3s": {"reset_s": 3},
    "R4 xa nhanh khi tinh": {"fastdrain": True},
    "R3+R4": {"reset_s": 3, "fastdrain": True},
    "R1+R3+R4": {"off_at": 20, "reset_s": 3, "fastdrain": True},
}


def main():
    sessions = [s for s in load_all(uta=True, nthu18=True, sust=True) if s["source"] != "own"]
    add_v3_labels(sessions)
    by_id = {s["session"]: s for s in sessions}
    seeds = [fold_scores(ROOT / f"runs/v3/C_s{k}", by_id) for k in range(3)]
    common = set.intersection(*(set(z) for z in seeds))
    Z = {k: np.mean([z[k] for z in seeds], 0) for k in common}
    print("session keys:", sorted(next(iter(by_id.values())).keys()))
    for name, rule in RULES.items():
        fa, hours, gaps, ev, hit, post, post_n, reach18, n18, reachS, nS, crit_aw = 0, 0.0, [], 0, 0, 0, 0, 0, 0, 0, 0, 0
        for key, z in Z.items():
            s = by_id[key]
            w, c = sim(z, s["found"], rule)
            on = onsets(w)
            if s["source"] == "nthu" and s.get("label_kind", "frame") == "frame":
                t = s["t_ms"] / 1000
                dt = np.diff(t, prepend=t[0])
                awake = s["target"] == 0
                aw_on = [i for i in on if awake[i]]
                fa += len(aw_on)
                hours += float(dt[awake & (dt < 1)].sum()) / 3600
                gaps += list(np.diff(t[aw_on])) if len(aw_on) > 1 else []
                crit_aw += int(c[awake].any())
                for i, j in _runs(s["label"]):
                    if s["label"][i] not in DROWSY:
                        continue
                    ev += 1
                    win = (t >= t[i]) & (t <= t[j - 1] + 1.0)
                    hit += int(w[win].any())
                    after = (t > t[j - 1] + 1.0) & (t <= t[j - 1] + 60) & awake
                    post += sum(1 for k in on if after[k])
                    post_n += 1
            elif s["source"] == "nthu":
                ok = s["found"] & ~s["calib"]
                if not ok.any():
                    continue
                if s["behavior"] == "nonsleepyCombination":
                    fa += len(on)
                    hours += ok.sum() / FPS / 3600
                    gaps += list(np.diff(on) / FPS) if len(on) > 1 else []
                    crit_aw += int(c.any())
                else:
                    n18 += 1
                    reach18 += int(w.any())
            elif s["source"] == "sust":
                if s["is_calib"] or not s["found"].any():
                    continue
                if s["level"] == "notdrowsy":
                    fa += len(on)
                    hours += len(z) / FPS / 3600
                    gaps += list(np.diff(on) / FPS) if len(on) > 1 else []
                    crit_aw += int(c.any())
                else:
                    nS += 1
                    reachS += int(w.any())
            elif s["source"] == "uta" and s["level"] == "alert":
                t = s["t_ms"] / 1000
                dt = np.diff(t, prepend=t[0])
                ok = ~s["calib"]
                aw_on = [i for i in on if ok[i]]
                fa += len(aw_on)
                hours += float(dt[ok & (dt < 1)].sum()) / 3600
                gaps += list(np.diff(t[aw_on])) if len(aw_on) > 1 else []
                crit_aw += int(c[ok].any())
        g = np.array(gaps)
        sens = np.mean([hit / ev, reach18 / n18, reachS / nS])
        print(f"{name:22s} FA/h {fa / hours:5.2f}  onsets<60s sau onset truoc {np.mean(g < 60) if len(g) else 0:.2f} "
              f"(n gap {len(g)})  re-warn 60s sau su kien/ev {post / max(post_n, 1):.2f}  "
              f"NTHU recall {hit / ev:.3f}  N18 {reach18 / n18:.3f}  SUST {reachS / nS:.3f}  sens {sens:.3f}  "
              f"awake sessions co do {crit_aw}  (awake h {hours:.2f})", flush=True)


if __name__ == "__main__":
    main()
