"""MediaPipe Face Landmarker wrapper returning raw output (478 landmarks, 52 blendshapes, 4x4 matrix)."""
from __future__ import annotations

import hashlib
from pathlib import Path

import mediapipe as mp
import numpy as np
from mediapipe.tasks import python
from mediapipe.tasks.python import vision

from wakeguard.config import FACE_LANDMARKER_PATH
from wakeguard.vision.face_types import BLENDSHAPE_NAMES, NUM_LANDMARKS, FaceResult  # noqa: F401 (re-export)

RUNNING_MODES = ("image", "video")


class Landmarker:
    def __init__(self, running_mode: str = "video", model_path: Path = FACE_LANDMARKER_PATH):
        if running_mode not in RUNNING_MODES:
            raise ValueError(f"unknown running_mode: {running_mode}")
        self.running_mode = running_mode
        self._model_path = Path(model_path)
        options = vision.FaceLandmarkerOptions(
            base_options=python.BaseOptions(model_asset_path=str(self._model_path)),
            running_mode=vision.RunningMode.VIDEO if running_mode == "video" else vision.RunningMode.IMAGE,
            num_faces=1,
            output_face_blendshapes=True,
            output_facial_transformation_matrixes=True,
        )
        self._detector = vision.FaceLandmarker.create_from_options(options)
        self._last_ts = -1

    def detect(self, rgb: np.ndarray, t_ms: int) -> FaceResult:
        image = mp.Image(image_format=mp.ImageFormat.SRGB, data=np.ascontiguousarray(rgb))
        if self.running_mode == "video":
            ts = max(int(t_ms), self._last_ts + 1)  # VIDEO mode needs strictly increasing timestamps
            self._last_ts = ts
            result = self._detector.detect_for_video(image, ts)
        else:
            result = self._detector.detect(image)

        if not result.face_landmarks:
            return FaceResult(None, None, None)
        lm = np.array([[p.x, p.y, p.z] for p in result.face_landmarks[0]], dtype=np.float32)
        scores = {c.category_name: c.score for c in result.face_blendshapes[0]}
        bs = np.array([scores[name] for name in BLENDSHAPE_NAMES], dtype=np.float32)
        tf = np.asarray(result.facial_transformation_matrixes[0], dtype=np.float32).reshape(4, 4)
        return FaceResult(lm, bs, tf)

    def info(self) -> dict:
        return {
            "backend": "mediapipe", "version": mp.__version__,
            "running_mode": self.running_mode,
            "model_file": self._model_path.name,
            "model_sha256": hashlib.sha256(self._model_path.read_bytes()).hexdigest(),
        }

    def close(self) -> None:
        self._detector.close()
