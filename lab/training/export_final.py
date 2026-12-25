"""Export the final GRU v3 ensemble for the Pi: one ONNX step model per seed + rule.json (dev machine only).

    python -m lab.training.export_final runs/v3/final/C_s0/final.pt runs/v3/final/C_s1/final.pt runs/v3/final/C_s2/final.pt \
        --out models/eye_gru_v3 --alpha 0.12 --delta 2.0

Each ONNX graph is one frame (lab/training/export_gru_onnx.Step): x (1, 15), h (1, H) -> z_episode, z_fatigue, h_next.
Checks before writing rule.json: every ONNX model replays a 600-frame random sequence to within 1e-4 of the
PyTorch full-sequence model, and the time for one frame of the whole ensemble on ONNX Runtime (1 thread).
The rule is read by wakeguard/model/gru_alarm.GruAlarm; the tank stays in lab/baselines/mlp/water_tank (unchanged).
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import onnxruntime as ort
import torch

from wakeguard.config import SCORE_DECAY, SCORE_INCREMENT_MODEL, THRESHOLD_LV1, THRESHOLD_LV2
from wakeguard.vision.features import FEATURE_NAMES
from lab.training.gru_model import EyeGRU
from lab.training.export_gru_onnx import Step

CALIB_S = 30.0
FPS = 12


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("ckpts", type=Path, nargs="+")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--alpha", type=float, required=True)
    ap.add_argument("--delta", type=float, required=True)
    a = ap.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(0)
    x = np.cumsum(rng.normal(0, 0.1, (600, len(FEATURE_NAMES))), axis=0).astype(np.float32)
    x[:, -1] = (rng.random(600) > 0.05).astype(np.float32)
    models, sessions = [], []
    for i, ck in enumerate(a.ckpts):
        c = torch.load(ck, map_location="cpu", weights_only=False)
        hid = int(c["hidden"])
        m = EyeGRU(n_hid=hid)
        m.load_state_dict(c["state_dict"])
        m.eval()
        name = f"eye_gru_v3_m{i}.onnx"
        torch.onnx.export(Step(m).eval(), (torch.zeros(1, len(FEATURE_NAMES)), torch.zeros(1, hid)),
                          str(a.out / name), input_names=["x", "h"], output_names=["z_episode", "z_fatigue", "h_next"],
                          opset_version=17, dynamo=False)
        with torch.no_grad():
            ref = m(torch.from_numpy(x)[None])[0][0].numpy()
        opts = ort.SessionOptions()
        opts.intra_op_num_threads = 1
        sess = ort.InferenceSession(str(a.out / name), opts, providers=["CPUExecutionProvider"])
        h, got = np.zeros((1, hid), np.float32), []
        for xt in x:
            ze, _, h = sess.run(None, {"x": xt[None], "h": h})
            got.append(ze[0])
        diff = float(np.abs(np.array(got) - ref).max())
        print(f"{name}: from {ck}, hidden {hid}, threshold {c['threshold_offset_logit']:.3f}, max |diff| {diff:.2e}")
        if diff > 1e-4:
            raise SystemExit(f"{name}: ONNX does not match PyTorch ({diff:.2e})")
        models.append({"file": name, "source_checkpoint": str(ck), "seed": c.get("seed"),
                       "threshold_offset_logit": float(c["threshold_offset_logit"]), "t_episode": c.get("t_episode")})
        sessions.append((sess, hid))
    hs = [np.zeros((1, hid), np.float32) for _, hid in sessions]
    times = []
    for xt in x:
        t0 = time.perf_counter()
        for j, (sess, _) in enumerate(sessions):
            _, _, hs[j] = sess.run(None, {"x": xt[None], "h": hs[j]})
        times.append(time.perf_counter() - t0)
    t = np.array(times[20:]) * 1000
    print(f"ensemble of {len(sessions)}, one frame on this machine: median {np.median(t):.3f} ms, p99 {np.percentile(t, 99):.3f} ms")
    rule = {"models": models, "hidden": sessions[0][1], "features": FEATURE_NAMES, "fps": FPS, "calib_s": CALIB_S,
            "ema_alpha": a.alpha, "delta": a.delta,
            "tank": {"inc": SCORE_INCREMENT_MODEL, "dec": SCORE_DECAY, "warning": THRESHOLD_LV1, "critical": THRESHOLD_LV2},
            "chosen_by": "lab/eval/tune_operating_point.py on runs/v3 (arm C, 3-seed ensemble), see docs/design/pipeline-gru.md"}
    (a.out / "rule.json").write_text(json.dumps(rule, indent=1), encoding="utf-8")
    print(f"wrote {a.out / 'rule.json'}")


if __name__ == "__main__":
    main()
