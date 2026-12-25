"""Camera preview for aiming the camera. In memory only, made only while a phone asks for it."""
from __future__ import annotations

import cv2
import numpy as np

from wakeguard.vision.features import EAR_POINTS

SIZE = (320, 240)
JPEG_QUALITY = 70
INTERVAL_S = 0.05
BOX = (171, 120, 63)     # BGR
EYE = (90, 200, 250)     # BGR


def render(rgb: np.ndarray, landmarks: np.ndarray | None) -> bytes:
    """Frame with face box and eye points -> mirrored JPEG."""
    img = cv2.resize(cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR), SIZE, interpolation=cv2.INTER_AREA)
    if landmarks is not None:
        w, h = SIZE
        xy = landmarks[:, :2] * (w, h)
        x0, y0 = xy.min(axis=0).astype(int)
        x1, y1 = xy.max(axis=0).astype(int)
        cv2.rectangle(img, (x0, y0), (x1, y1), BOX, 2)
        for x, y in xy[EAR_POINTS].astype(int):
            cv2.circle(img, (int(x), int(y)), 2, EYE, -1)
    img = cv2.flip(img, 1)
    ok, buf = cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, JPEG_QUALITY])
    return buf.tobytes() if ok else b""
