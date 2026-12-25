"""Replay the exported eye GRU on ONNX Runtime only (numpy + onnxruntime, as on the Pi) and time it.

    python -m lab.training.check_gru_onnx models/eye_gru [--threads 1]

Checks the step-by-step ONNX outputs against the PyTorch full-sequence reference saved by lab/training/export_gru_onnx.py
(max abs logit difference), then times one call per frame.
"""
from __future__ import annotations

import argparse
import time
from pathlib import Path

import numpy as np
import onnxruntime as ort


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("model", type=Path)
    ap.add_argument("--threads", type=int, default=1)
    args = ap.parse_args()
    opts = ort.SessionOptions()
    opts.intra_op_num_threads = args.threads
    sess = ort.InferenceSession(str(args.model.with_suffix(".onnx")), opts, providers=["CPUExecutionProvider"])
    ref = np.load(args.model.with_suffix(".ref.npz"))
    hid = sess.get_inputs()[1].shape[1]
    h = np.zeros((1, hid), np.float32)
    ze, zf, times = [], [], []
    for x in ref["x"]:
        t0 = time.perf_counter()
        a, b, h = sess.run(None, {"x": x[None], "h": h})
        times.append(time.perf_counter() - t0)
        ze.append(a[0]), zf.append(b[0])
    de = float(np.abs(np.array(ze) - ref["z_episode"]).max())
    df = float(np.abs(np.array(zf) - ref["z_fatigue"]).max())
    t = np.array(times[20:]) * 1000
    print(f"max |diff| episode {de:.2e} fatigue {df:.2e}  {'OK' if max(de, df) < 1e-4 else 'MISMATCH'}")
    print(f"per frame: median {np.median(t):.3f} ms, p99 {np.percentile(t, 99):.3f} ms ({args.threads} thread)")


if __name__ == "__main__":
    main()
