"""Shared camera quality gates: same results as the collector's original pre-check code (its logic is copied below),
so moving it into wakeguard/calibration changed nothing for data collection."""
from __future__ import annotations

import numpy as np

from wakeguard.calibration.quality import QualityWindow, passed


def legacy_precheck(frames):
    """The collector's pre-check before 2026-11-24 (lab/collect/session.py), frames: (t_ns, found, bright)."""
    pc = {"start_ns": None, "frames": 0, "faces": 0, "bright": []}
    for t_ns, found, bright in frames:
        pc["start_ns"] = pc["start_ns"] or t_ns
        pc["frames"] += 1
        pc["faces"] += int(found)
        pc["bright"].append(bright)
        elapsed = (t_ns - pc["start_ns"]) / 1e9
        if elapsed < 10.0:
            continue
        face = pc["faces"] / pc["frames"]
        b = float(np.mean(pc["bright"]))
        fps = pc["frames"] / elapsed
        return [
            {"name": "Thấy mặt", "value": f"{face:.0%}", "ok": face >= 0.95, "need": ">= 95%"},
            {"name": "Độ sáng", "value": f"{b:.0f}", "ok": 40.0 <= b <= 220.0, "need": "40–220"},
            {"name": "FPS", "value": f"{fps:.1f}", "ok": fps >= 10.0, "need": ">= 10"},
        ]
    return None


def new_precheck(frames):
    q = QualityWindow()
    for t_ns, found, bright in frames:
        r = q.add(t_ns / 1e9, found, bright)
        if r is not None:
            return r
    return None


def test_same_as_legacy_on_random_sessions():
    rng = np.random.default_rng(0)
    for _ in range(200):
        fps = rng.uniform(6, 20)
        n = int(fps * 12)
        t0 = int(rng.integers(1, 10**12))
        p_face = rng.uniform(0.8, 1.0)
        frames = [(t0 + int(i / fps * 1e9), bool(rng.random() < p_face), float(rng.uniform(20, 240)))
                  for i in range(n)]
        assert new_precheck(frames) == legacy_precheck(frames)


def test_dark_room_fails():
    frames = [(int(i / 15 * 1e9) + 1, True, 20.0) for i in range(200)]
    checks = new_precheck(frames)
    assert not passed(checks) and [c["ok"] for c in checks] == [True, False, True]
