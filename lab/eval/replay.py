"""Replay recorded sessions through the runtime rules (wakeguard.monitor.Rules), frame by frame.

    python lab/eval/replay.py            # from the repo root; dev machine only (loads the datasets), no training

Feeds each session's out-of-fold GRU scores (runs/v3/C_s{0,1,2}, EMA alpha 0.12, as lab/eval/alert_eval/ncap.py)
and its raw features + calibration baseline into the same Rules object the product runs, at t = frame / 12 s.
Checks:
  1. the runtime onsets match the reference implementation in ncap.py frame by frame (L1 arm A2, L2, L3);
  2. false alerts / h and reach for every layer, pooled as in lab/eval/alert_eval/final.py.
Why: the alert rules were chosen on the reference code; this proves the product code is the same rule.
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

ROOT = Path.cwd()
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "lab/eval/alert_eval"))
import ncap as N  # noqa: E402  (loads data + out-of-fold scores, prints its own tables)

from wakeguard.monitor import Rules  # noqa: E402
from wakeguard.state_machine import State  # noqa: E402

FPS = N.FPS
LAYERS = ("L1:A1", "L1:A2", "L1:A3", "L1:A4", "L2", "L3", "distraction")


def run_rules(s, e) -> dict[str, np.ndarray]:
    r = Rules()
    sm = r.sm
    sm.go(0.0, State.SELF_TEST)
    sm.go(0.0, State.CALIBRATING)
    sm.calibration_done(0.0)  # out-of-fold scores already carry the driver's offset
    r.set_baseline(s["base"])
    n = len(e)
    on = {k: np.zeros(n, bool) for k in LAYERS}
    found, raw = s["found"], s["raw"]
    for i in range(n):
        out = r.step(i / FPS, raw[i] if found[i] else None, float(e[i]) if e[i] > -9 else None)
        for k in out.onsets:
            if k in on:
                on[k][i] = True
    return on


def main() -> None:
    rows = {}
    mism = {"L1:A2": 0, "L2": 0, "L3": 0}
    n_sess = 0
    for g, v in N.groups.items():
        for s, z, e, aw in v:
            n_sess += 1
            on = run_rules(s, e)
            ref = {"L1:A2": N.l1(e, s["found"], 120, 2.0, 0.3),
                   "L2": N.runlen(N.closure(s, "p_0.3_0.7")) == int(2.0 * FPS),
                   "L3": N.runlen(N.closure(s, "p_0.3_0.7")) == int(3.0 * FPS)}
            for k in mism:
                mism[k] += int(not np.array_equal(on[k], ref[k]))
            rows.setdefault(g, []).append((s, on, aw))
    print(f"\n== runtime vs reference, sessions with any onset difference (of {n_sess}) ==")
    for k, m in mism.items():
        print(f"{k:6s} {m}")

    def stats(fn):
        n = 0
        h = 0.0
        r = {"n18_sleepy": [], "uta_drowsy": []}
        for g, v in rows.items():
            for s, on, aw in v:
                o = fn(on)
                if g in N.AW:
                    n += int((o & aw).sum())
                    h += ((s["target"] == 0).sum() if g == "nthu_framed" else aw.sum()) / FPS / 3600
                elif g in r:
                    r[g].append(o[aw].any())
        return n, h, {g: float(np.mean(x)) if x else float("nan") for g, x in r.items()}

    print("\n== runtime rules: false alerts on awake data, reach on drowsy data ==")
    for name, fn in [(k, (lambda k: lambda on: on[k])(k)) for k in LAYERS] + [
            ("L1:A2 + L2", lambda on: on["L1:A2"] | on["L2"])]:
        n, h, r = stats(fn)
        print(f"{name:12s} false {n:3d} in {h:.1f} h = {n / h:.2f}/h  N18 sleepy {r['n18_sleepy']:.2f}  "
              f"UTA drowsy {r['uta_drowsy']:.2f}")


if __name__ == "__main__":
    main()
