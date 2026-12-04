"""INT8 static quantization of the 478-point face landmark model, then speed and output error vs the float model.

Run on the Pi from the repo root: python lab/eval/quant_mesh_int8.py (writes into bench/; rejected 2026-12-04,
see docs/design/pipeline-gru.md "Pi 4 timing")
Calibration and test inputs are the model's real inputs (256x256 face crops) captured from video S04:
even-indexed captures calibrate, odd-indexed ones are held out for the comparison.
"""
import sys
import time

import numpy as np
import onnxruntime as ort
from onnxruntime.quantization import CalibrationDataReader, QuantFormat, QuantType, quantize_static
from onnxruntime.quantization.shape_inference import quant_pre_process

sys.path.insert(0, ".")
from lab.eval.run_video import frames_at  # noqa: E402
from wakeguard.vision.capture import apply_color_mode  # noqa: E402
from wakeguard.vision.face_onnx import FaceOnnx  # noqa: E402

SRC = "models/face_onnx/face_landmarks_detector.onnx"
PRE = "bench/mesh.pre.onnx"
OUT = "bench/face_landmarks_detector.int8.onnx"

# 1. capture real mesh inputs, one every 6th frame across the whole video (~400 crops)
face = FaceOnnx()
caps = []
run = face._mesh.run
def hook(names, feed, *a, **k):  # noqa: E302
    caps.append(next(iter(feed.values())).copy())
    return run(names, feed, *a, **k)
face._mesh.run = hook
for i, (_, rgb) in enumerate(frames_at("bench/S04_20261101-162130.mp4", 12)):
    if i % 6 == 0:
        face.detect(apply_color_mode(rgb, "gray3"))
face.close()
calib, test = caps[0::2], caps[1::2]
in_name = ort.InferenceSession(SRC, providers=["CPUExecutionProvider"]).get_inputs()[0].name
print(f"captured {len(caps)} crops: {len(calib)} calibration, {len(test)} held out; shape {caps[0].shape}", flush=True)


class Reader(CalibrationDataReader):
    def __init__(self):
        self.it = iter([{in_name: x} for x in calib])

    def get_next(self):
        return next(self.it, None)


# 2. quantize (QDQ, int8 weights per channel, uint8 activations, MinMax calibration)
t = time.time()
quant_pre_process(SRC, PRE, skip_symbolic_shape=True)  # input shape is fixed (256x256), sympy not needed
quantize_static(PRE, OUT, Reader(), quant_format=QuantFormat.QDQ, per_channel=True,
                activation_type=QuantType.QUInt8, weight_type=QuantType.QInt8)
print(f"quantized in {time.time() - t:.0f} s -> {OUT}", flush=True)

# 3. speed and output error on held-out crops (same session options as the product)
def session(path):  # noqa: E302
    o = ort.SessionOptions()
    o.intra_op_num_threads = 0
    o.add_session_config_entry("session.intra_op.allow_spinning", "0")
    return ort.InferenceSession(path, o, providers=["CPUExecutionProvider"])

fp, q = session(SRC), session(OUT)
for s in (fp, q):  # warm-up
    for x in test[:10]:
        s.run(None, {in_name: x})
res = {}
for name, s in (("float", fp), ("int8", q)):
    ts, outs = [], []
    for x in test:
        t0 = time.perf_counter()
        outs.append(s.run(None, {in_name: x}))
        ts.append((time.perf_counter() - t0) * 1000)
    res[name] = outs
    print(f"{name:5s}: median {np.median(ts):5.1f} ms, p95 {np.percentile(ts, 95):5.1f} ms", flush=True)

lm_f = np.stack([o[0].reshape(-1, 3) for o in res["float"]])  # (n, 478, 3) in crop pixels (256 x 256)
lm_q = np.stack([o[0].reshape(-1, 3) for o in res["int8"]])
d = np.linalg.norm(lm_f[..., :2] - lm_q[..., :2], axis=-1)
EYES = [33, 160, 158, 133, 153, 144, 362, 385, 387, 263, 373, 380]
pf = np.array([o[1].ravel()[0] for o in res["float"]])
pq = np.array([o[1].ravel()[0] for o in res["int8"]])
print(f"landmark error (px on the 256 crop): all points median {np.median(d):.2f} p95 {np.percentile(d, 95):.2f}; "
      f"12 eye points median {np.median(d[:, EYES]):.2f} p95 {np.percentile(d[:, EYES], 95):.2f} max {d[:, EYES].max():.2f}")
print(f"face-presence logit |diff| median {np.median(np.abs(pf - pq)):.3f} max {np.abs(pf - pq).max():.3f}")
