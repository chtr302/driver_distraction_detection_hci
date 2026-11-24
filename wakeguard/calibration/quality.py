"""Camera quality gates over a short window, shared by the data collector's pre-check (lab/collect) and the
product's calibration (wakeguard). Why shared: if the two used different bars, the model would be trained on data
that passed one test and run on video that passed another.

Window checks (docs/design/data-collection.md section 9): face found >= 95% of frames, mean brightness 40-220,
processed fps >= 10. Each check is {"name", "value", "ok", "need"} with the Vietnamese labels the pages show.
Callers may append their own checks (the collector adds the Pi power supply).
"""
from __future__ import annotations

import numpy as np

from wakeguard import config as C


class QualityWindow:
    def __init__(self, duration_s: float = C.QUALITY_WINDOW_S, min_face: float = C.QUALITY_MIN_FACE,
                 brightness: tuple[float, float] = C.QUALITY_BRIGHTNESS, min_fps: float = C.QUALITY_MIN_FPS):
        self.duration_s, self.min_face, self.brightness, self.min_fps = duration_s, min_face, brightness, min_fps
        self.reset()

    def reset(self) -> None:
        self.start: float | None = None
        self.frames = 0
        self.faces = 0
        self.bright: list[float] = []
        self.elapsed = 0.0

    @property
    def remaining_s(self) -> float:
        return max(0.0, self.duration_s - self.elapsed)

    def add(self, t_s: float, found: bool, bright: float) -> list[dict] | None:
        """One frame. Returns the checks once the window is complete, else None."""
        if self.start is None:
            self.start = t_s
        self.frames += 1
        self.faces += int(found)
        self.bright.append(bright)
        self.elapsed = t_s - self.start
        if self.elapsed < self.duration_s:
            return None
        return self.checks()

    def checks(self) -> list[dict]:
        face = self.faces / max(self.frames, 1)
        b = float(np.mean(self.bright)) if self.bright else 0.0
        fps = self.frames / self.elapsed if self.elapsed > 0 else 0.0
        lo, hi = self.brightness
        return [
            {"name": "Thấy mặt", "value": f"{face:.0%}", "ok": face >= self.min_face, "need": f">= {self.min_face:.0%}"},
            {"name": "Độ sáng", "value": f"{b:.0f}", "ok": lo <= b <= hi, "need": f"{lo:.0f}–{hi:.0f}"},
            {"name": "FPS", "value": f"{fps:.1f}", "ok": fps >= self.min_fps, "need": f">= {self.min_fps:.0f}"},
        ]


def passed(checks: list[dict]) -> bool:
    return all(c["ok"] for c in checks)
