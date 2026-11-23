"""Can the system see the driver? A monitor that is blind must say so, never stay silent (Euro NCAP: within 10 s).

- no_face: no face for more than 10 s (camera covered, driver turned away, sunglasses, IR lamps off).
- slow: processed fps over the last 5 s below 8 (the 12 fps rules lose their timing).
Camera stalls (no frame at all) are detected by the app loop, which owns the camera (state_machine.FAULT).
"""
from __future__ import annotations

from collections import deque

from wakeguard import config as C

EPS = 1e-6


class Health:
    def __init__(self):
        self._last_face: float | None = None
        self._start: float | None = None
        self.no_face = False
        self.no_face_s = 0.0
        self._times: deque[float] = deque()
        self.fps = 0.0
        self.slow = False

    def step(self, t: float, face: bool) -> list[str]:
        """Returns onsets/offsets of this frame: "no_face", "face_back", "slow", "fps_ok"."""
        ev = []
        if self._start is None:
            self._start = t
        if face:
            self._last_face = t
        self.no_face_s = t - (self._last_face if self._last_face is not None else self._start)
        if not self.no_face and self.no_face_s > C.NO_FACE_S + EPS:
            self.no_face = True
            ev.append("no_face")
        elif self.no_face and face:
            self.no_face = False
            ev.append("face_back")

        self._times.append(t)
        while self._times and self._times[0] < t - C.HEALTH_FPS_WINDOW_S:
            self._times.popleft()
        span = t - self._start
        if span >= C.HEALTH_FPS_WINDOW_S:
            self.fps = len(self._times) / C.HEALTH_FPS_WINDOW_S
            if not self.slow and self.fps < C.MIN_FPS:
                self.slow = True
                ev.append("slow")
            elif self.slow and self.fps >= C.MIN_FPS + 1.0:  # 1 fps hysteresis
                self.slow = False
                ev.append("fps_ok")
        return ev
