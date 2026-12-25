"""Drowsiness score from three GRU models (ONNX Runtime).

Each model's output minus this driver's calibration offset and the threshold, then averaged and smoothed (EMA)."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import onnxruntime as ort


class GruAlarm:
    def __init__(self, model_dir: str | Path, threads: int = 1):
        d = Path(model_dir)
        self.rule = json.loads((d / "rule.json").read_text(encoding="utf-8"))
        opts = ort.SessionOptions()
        opts.intra_op_num_threads = threads
        self.sess = [ort.InferenceSession(str(d / m["file"]), opts, providers=["CPUExecutionProvider"])
                     for m in self.rule["models"]]
        self.thr = np.array([m["threshold_offset_logit"] for m in self.rule["models"]], np.float32)
        self.hid = int(self.rule["hidden"])
        self.calib_frames = int(self.rule["calib_s"] * self.rule["fps"])
        self.reset()

    def reset(self, keep_calibration: bool = False) -> None:
        """Clears the GRU memory and, by default, the driver's offset."""
        self.h = [np.zeros((1, self.hid), np.float32) for _ in self.sess]
        self.s: float | None = None
        self.last_z: float | None = None
        if not keep_calibration:
            self.calib: list[np.ndarray] = []
            self.offset: np.ndarray | None = None

    @property
    def calibrating(self) -> bool:
        return self.offset is None

    def step(self, x: np.ndarray, face_found: bool) -> bool:
        """Feeds one frame (15 features); True when the smoothed score passes the limit."""
        x = np.asarray(x, np.float32).reshape(1, -1)
        z = np.empty(len(self.sess), np.float32)
        for i, sess in enumerate(self.sess):  # runs without a face too, as in training
            ze, _, h = sess.run(None, {"x": x, "h": self.h[i]})
            self.h[i], z[i] = np.asarray(h), np.asarray(ze)[0]
        if not face_found:
            return False
        if self.offset is None:
            self.calib.append(z)
            if len(self.calib) >= self.calib_frames:
                self.offset = np.median(np.stack(self.calib), axis=0)
                self.calib = []
            return False
        zz = float(np.mean(z - self.offset - self.thr))
        self.last_z = zz  # before smoothing
        a = float(self.rule["ema_alpha"])
        self.s = zz if self.s is None else self.s + a * (zz - self.s)
        return self.s > float(self.rule["delta"])
