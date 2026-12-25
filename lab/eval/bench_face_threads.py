"""Time FaceOnnx on the same pre-decoded frames under several onnxruntime thread settings.

Run on the Pi from the repo root, with the S04 video copied to bench/: python lab/eval/bench_face_threads.py
Results 2026-12-04: docs/design/pipeline-gru.md "Pi 4 timing".
"""
import sys
import time

import numpy as np

sys.path.insert(0, ".")
from lab.eval.run_video import frames_at  # noqa: E402
from wakeguard.vision.capture import apply_color_mode  # noqa: E402
from wakeguard.vision.face_onnx import FaceOnnx  # noqa: E402

N = 300
frames = []
for _, rgb in frames_at("bench/S04_20261101-162130.mp4", 12):
    frames.append(apply_color_mode(rgb, "gray3"))
    if len(frames) >= N + 20:
        break


def timed(sess, store):
    run = sess.run

    def wrapped(*a, **k):
        t = time.perf_counter()
        out = run(*a, **k)
        store.append((time.perf_counter() - t) * 1000)
        return out
    sess.run = wrapped


for threads, spin in [(0, False), (1, False), (2, False), (3, False), (4, False), (2, True), (4, True)]:
    f = FaceOnnx(threads=threads, spinning=spin)
    det, mesh, bs = [], [], []
    for s, st in ((f._det, det), (f._mesh, mesh), (f._bs, bs)):
        timed(s, st)
    for img in frames[:20]:  # warm-up
        f.detect(img)
    det.clear(); mesh.clear(); bs.clear()
    tot = []
    for img in frames[20:]:
        t = time.perf_counter()
        f.detect(img)
        tot.append((time.perf_counter() - t) * 1000)
    med = lambda v: float(np.median(v)) if v else 0.0  # noqa: E731
    print(f"threads={threads} spin={int(spin)}: total median {med(tot):5.1f} p95 {np.percentile(tot, 95):5.1f} ms | "
          f"detector {med(det):4.1f} ms x{len(det)} | landmarks {med(mesh):4.1f} | blendshapes {med(bs):4.1f} | "
          f"other {med(tot) - med(mesh) - med(bs):4.1f}", flush=True)
    f.close()
