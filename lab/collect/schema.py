"""CSV schema of a collection session (spec: docs/design/data-collection.md, section 5).

Pure stdlib + numpy so it can run on the Pi and in the validator.
"""
from __future__ import annotations

from wakeguard.vision.face_types import BLENDSHAPE_NAMES, NUM_LANDMARKS, FaceResult

SPEC_VERSION = "1.0-draft"

LABELS = ("normal", "talking", "eyes_half", "eyes_closed", "yawn", "nodding", "unlabeled")
LABEL_SOURCES = ("script", "operator")
MARKERS = ("", "stage_start", "stage_end", "cue", "mark", "abort")

TIME_COLUMNS = ["frame_idx", "sec", "frame_in_sec", "t_ms", "face_found"]
LANDMARK_COLUMNS = [f"lm{i:03d}_{axis}" for i in range(NUM_LANDMARKS) for axis in "xyz"]
BLENDSHAPE_COLUMNS = [f"bs_{name}" for name in BLENDSHAPE_NAMES]
MATRIX_COLUMNS = [f"tf_r{r}c{c}" for r in range(4) for c in range(4)]
TAIL_COLUMNS = ["stage", "label", "label_src", "marker", "proc_ms", "brightness"]
COLUMNS = TIME_COLUMNS + LANDMARK_COLUMNS + BLENDSHAPE_COLUMNS + MATRIX_COLUMNS + TAIL_COLUMNS

_EMPTY_FACE = "," * (len(LANDMARK_COLUMNS) + len(BLENDSHAPE_COLUMNS) + len(MATRIX_COLUMNS) - 1)


def header_line() -> str:
    return ",".join(COLUMNS) + "\n"


def _join(values, fmt: str) -> str:
    return ",".join(map(fmt.format, values.ravel().tolist()))


class RowBuilder:
    """Turns one processed frame into one CSV line; tracks frame_idx / sec / frame_in_sec."""

    def __init__(self):
        self.frame_idx = 0
        self._sec = -1
        self._frame_in_sec = 0

    def build(self, t_ms: int, face: FaceResult, stage: str, label: str, label_src: str,
              marker: str, proc_ms: float, brightness: float) -> str:
        sec = t_ms // 1000
        if sec != self._sec:
            self._sec, self._frame_in_sec = sec, 0
        if face.found:
            face_part = ",".join((_join(face.landmarks, "{:.5f}"),
                                  _join(face.blendshapes, "{:.4f}"),
                                  _join(face.matrix, "{:.4f}")))
        else:
            face_part = _EMPTY_FACE
        line = (f"{self.frame_idx},{sec},{self._frame_in_sec},{t_ms},{int(face.found)},{face_part},"
                f"{stage},{label},{label_src},{marker},{proc_ms:.1f},{brightness:.1f}\n")
        self.frame_idx += 1
        self._frame_in_sec += 1
        return line
