"""Option C for distraction: does eye gaze (MediaPipe eyeLook* blendshapes) add to head pose?

    python lab/eval/gaze_eval.py        # from the repo root; dev machine only, no training

Gaze per frame, relative to the driver's calibration (median over the calibration frames, like the other features):
  h = (eyeLookOutLeft + eyeLookInRight)/2 - (eyeLookInLeft + eyeLookOutRight)/2   (> 0: eyes toward the subject's left)
  v = (eyeLookUpLeft + eyeLookUpRight)/2 - (eyeLookDownLeft + eyeLookDownRight)/2 (> 0: up)
Combined direction = head angle + k x gaze, k in degrees per blendshape unit (searched; sign found from the data).
Off road = |yaw_dir| > Y or pitch_dir < -P, accumulated >= 3 s with 0.5 s gaps (as wakeguard/rules/distraction.py).
Out of date (2026-12-25): looking DOWN raises the pitch, so `pitch_dir < -P` tests looking up. The runtime rule had the
same mistake and is fixed; this script is left as it was when its published numbers were made.
Scored on:
  NTHU-18 head_aside runs >= 3 s (recall), NTHU-18 nonsleepy head_normal + UTA alert (false / h),
  SUST not-drowsy clips (onsets / h: an upper bound, SUST has no gaze label).
Every choice is made on the same data: indicative, not a held-out result.
"""
from __future__ import annotations

import itertools
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path.cwd()))
import lab.training.eye_dataset as E  # noqa: E402

_orig = E._session


def _session_with_bs(d, *a, **k):
    out = _orig(d, *a, **k)
    out["bs52"], out["bs52_names"] = d["bs52"], d["bs52_names"]
    return out


E._session = _session_with_bs
from lab.training.eye_dataset import _runs, load_all  # noqa: E402
from lab.training.train_v3 import add_v3_labels  # noqa: E402

FPS = 12


def gaze(s):
    names = [str(n)[3:] for n in s["bs52_names"]]
    b = s["bs52"]
    g = lambda n: b[:, names.index(n)]  # noqa: E731
    h = (g("eyeLookOutLeft") + g("eyeLookInRight")) / 2 - (g("eyeLookInLeft") + g("eyeLookOutRight")) / 2
    v = (g("eyeLookUpLeft") + g("eyeLookUpRight")) / 2 - (g("eyeLookDownLeft") + g("eyeLookDownRight")) / 2
    cal = s["found"] & s["calib"] if s["calib"].any() else s["found"]
    if not cal.any():
        cal = s["found"]
    return h - np.median(h[cal]), v - np.median(v[cal])


def offroad(y, p, h, v, f, Y, P, kh, kv, gate=None):
    """gate None: additive (head + k x gaze). gate g: head away AND the eyes not turned back toward the road
    by more than g (compensatory gaze: head turned, eyes still on the road)."""
    if gate is None:
        return f & ((np.abs(y + kh * h) > Y) | (p + kv * v < -P))
    return f & (((np.abs(y) > Y) & (np.sign(y) * h > -gate)) | (p < -P))


def onsets(off, lost, T=3.0, gap=0.5):
    out = np.zeros(len(off), bool)
    acc = ong = 0.0
    fired = prev = False
    for i in range(len(off)):
        o = off[i] or (lost[i] and prev)
        if o:
            acc += 1 / FPS
            ong = 0.0
            prev = True
        else:
            ong += 1 / FPS
            if ong > gap:
                acc, fired, prev = 0.0, False, False
        if acc >= T - 1e-9 and not fired:
            out[i] = fired = True
    return out


def main():
    ss = [s for s in load_all(uta=True, nthu18=True, sust=True) if s["source"] != "own"]
    add_v3_labels(ss)
    sets = {"aside": [], "n18_awake": [], "uta_awake": [], "sust_awake": []}
    for s in ss:
        if s["source"] == "nthu" and s.get("head") is not None:
            hd = np.asarray(s["head"]).astype(str)
            if s["behavior"] == "nonsleepyCombination":
                sets["n18_awake"].append((s, ~s["calib"] & (hd == "head_normal")))
            sets["aside"].append((s, hd))
        elif s["source"] == "uta" and s["level"] == "alert":
            sets["uta_awake"].append((s, ~s["calib"]))
        elif s["source"] == "sust" and not s["is_calib"] and s["level"] == "notdrowsy":
            sets["sust_awake"].append((s, np.ones(len(s["found"]), bool)))
    pre = {}
    for k, v in sets.items():
        for s, _ in v:
            if id(s) not in pre:
                h, vv = gaze(s)
                d = s["raw"][:, 10:13] - s["base"][10:13]
                pre[id(s)] = (d[:, 1], d[:, 0], h, vv, s["found"])

    # 1. does gaze move with the head, and which sign?
    yaw_a, h_a = [], []
    for s, hd in sets["aside"]:
        y, p, h, v, f = pre[id(s)]
        m = f & (hd == "head_aside")
        yaw_a += list(y[m])
        h_a += list(h[m])
    yaw_a, h_a = np.array(yaw_a), np.array(h_a)
    print(f"head_aside frames {len(yaw_a)}: corr(yaw, gaze h) = {np.corrcoef(yaw_a, h_a)[0, 1]:+.2f}; "
          f"|h| p50/p90 aside {np.percentile(np.abs(h_a), 50):.2f}/{np.percentile(np.abs(h_a), 90):.2f}")
    hn = np.concatenate([pre[id(s)][2][pre[id(s)][4] & m] for s, m in sets["n18_awake"]])
    print(f"head_normal awake frames: |h| p50/p90 {np.percentile(np.abs(hn), 50):.2f}/{np.percentile(np.abs(hn), 90):.2f}")

    def score(Y, P, kh, kv, gate=None):
        res = {}
        for name in ("n18_awake", "uta_awake", "sust_awake"):
            n = 0
            hrs = 0.0
            for s, m in sets[name]:
                y, p, h, v, f = pre[id(s)]
                off = offroad(y, p, h, v, f, Y, P, kh, kv, gate)
                o = onsets(off, ~f)
                n += int((o & m).sum())
                hrs += m.sum() / FPS / 3600
            res[name] = n / hrs
        ev = hit = 0
        for s, hd in sets["aside"]:
            y, p, h, v, f = pre[id(s)]
            off = offroad(y, p, h, v, f, Y, P, kh, kv, gate)
            o = onsets(off, ~f)
            ok = ~s["calib"]
            for i, j in _runs(hd):
                if hd[i] == "head_aside" and j - i >= 3 * FPS and ok[i]:
                    ev += 1
                    hit += o[i:min(j + 6, len(o))].any()
        res["recall"] = hit / max(ev, 1)
        return res

    print("\n Y   P   kh/gate kv | n18 FA/h  UTA FA/h  SUST on/h | head_aside recall")
    sign = 1.0 if np.corrcoef(yaw_a, h_a)[0, 1] >= 0 else -1.0
    rows = []
    grid = [(Y, P, kh, kv, None) for Y, P, kh, kv in itertools.product([25, 30], [20], [-40, -20, 0, 20, 40, 60], [0, 20])]
    grid += [(25, 20, 0, 0, g) for g in (0.1, 0.2, 0.3)]
    for Y, P, kh, kv, gate in grid:
        r = score(Y, P, sign * kh, kv, gate)
        rows.append((Y, P, kh, kv, gate, r))
        tag = f"gate {gate}" if gate is not None else f"{sign * kh:+4.0f} {kv:4d}"
        print(f"{Y:3d} {P:3d} {tag:>9s} | {r['n18_awake']:8.2f}  {r['uta_awake']:8.2f}  "
              f"{r['sust_awake']:9.2f} | {r['recall']:.2f}", flush=True)


if __name__ == "__main__":
    main()
