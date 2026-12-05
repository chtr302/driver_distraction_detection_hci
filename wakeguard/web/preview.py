"""Camera preview for the app: a small JPEG of what the model sees, with the face box and eye points drawn on it.

Why: installing and aiming the camera, focusing the lens and checking the light need a picture; without one the
app can only say "no face". Privacy: the image lives in memory only (never on disk, never in a trip log), is made
only while a phone is asking for it (web/state.Shared.want_preview), and leaves the Pi only over its own
password-protected access point. Cost on the Pi: measured in docs/design/pipeline-gru.md ("Camera preview").
"""
from __future__ import annotations

import cv2
import numpy as np

from wakeguard.vision.features import EAR_POINTS

SIZE = (320, 240)        # width, height of the JPEG
JPEG_QUALITY = 70
INTERVAL_S = 0.05        # every processed frame: the 12 fps loop takes frames 67 or 100 ms apart (camera at 30 fps)
BOX = (171, 120, 63)     # BGR of the UI accent #3f78ab
EYE = (90, 200, 250)     # BGR, amber-ish, readable on a gray image


def render(rgb: np.ndarray, landmarks: np.ndarray | None) -> bytes:
    """RGB frame (as fed to the face model) + normalized landmarks (478, 3) or None -> mirrored JPEG bytes."""
    img = cv2.resize(cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR), SIZE, interpolation=cv2.INTER_AREA)
    if landmarks is not None:
        w, h = SIZE
        xy = landmarks[:, :2] * (w, h)
        x0, y0 = xy.min(axis=0).astype(int)
        x1, y1 = xy.max(axis=0).astype(int)
        cv2.rectangle(img, (x0, y0), (x1, y1), BOX, 2)
        for x, y in xy[EAR_POINTS].astype(int):
            cv2.circle(img, (int(x), int(y)), 2, EYE, -1)
    img = cv2.flip(img, 1)  # mirror: the driver sees himself as in a mirror
    ok, buf = cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, JPEG_QUALITY])
    return buf.tobytes() if ok else b""
