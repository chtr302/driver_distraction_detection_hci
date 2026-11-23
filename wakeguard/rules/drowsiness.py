"""L1 drowsiness: a state over minutes, not a one-second event.

Fires when, over the last window_s seconds, at least half the window has a face and the share of face frames with
EMA(z) > delta is >= share; then stays quiet for refractory_s. Several parameter sets ("arms") run side by side on
the same EMA, so the RL layer (learning/bandit.py) can learn from every arm while only the chosen one sounds.
Window membership is by timestamp; the face-coverage test counts face time as frames x 1/FPS, which equals the
frame count of lab/eval/alert_eval/ncap.py l1() at a steady 12 fps.
"""
from __future__ import annotations

from collections import deque
from dataclasses import dataclass

from wakeguard import config as C

EPS = 1e-6


@dataclass(frozen=True)
class L1Params:
    window_s: float = C.L1_WINDOW_S
    delta: float = C.L1_DELTA
    share: float = C.L1_SHARE

    def clamped(self) -> "L1Params":
        """Adaptation may only move L1 inside the measured bounds (CLAUDE.md: bounded parameters)."""
        b = C.L1_BOUNDS
        clip = lambda v, lo_hi: min(max(v, lo_hi[0]), lo_hi[1])  # noqa: E731
        return L1Params(clip(self.window_s, b["window_s"]), clip(self.delta, b["delta"]), clip(self.share, b["share"]))


class L1Arm:
    def __init__(self, params: L1Params, refractory_s: float = C.L1_REFRACTORY_S):
        self.p = params.clamped()
        self.refractory_s = refractory_s
        self._buf: deque[tuple[float, bool, bool]] = deque()  # (t, face, hot)
        self._n_face = 0
        self._n_hot = 0
        self._next_allowed = float("-inf")
        self.share_now = 0.0

    def step(self, t: float, face: bool, ema: float | None) -> bool:
        """Returns True on the frame where L1 fires (onset)."""
        hot = face and ema is not None and ema > self.p.delta
        self._buf.append((t, face, hot))
        self._n_face += face
        self._n_hot += hot
        while self._buf and self._buf[0][0] <= t - self.p.window_s + EPS:
            _, f, h = self._buf.popleft()
            self._n_face -= f
            self._n_hot -= h
        self.share_now = self._n_hot / max(self._n_face, 1)
        covered = self._n_face >= C.L1_MIN_FACE_SHARE * self.p.window_s * C.FPS - EPS
        if covered and self.share_now >= self.p.share and t >= self._next_allowed - EPS:
            self._next_allowed = t + self.refractory_s
            return True
        return False


DEFAULT_ARMS = {  # measured candidates (ncap.py, out-of-fold): FA/h, NTHU-18 sleepy reach, UTA drowsy reach
    "A1": L1Params(60.0, 2.0, 0.2),   # 0.89/h, 0.72, 0.23
    "A2": L1Params(120.0, 2.0, 0.3),  # 0.49/h, 0.60, 0.21  (default)
    "A3": L1Params(60.0, 3.0, 0.1),   # 0.41/h, 0.58, 0.17
    "A4": L1Params(120.0, 3.0, 0.3),  # 0.08/h, 0.40, 0.15
}
DEFAULT_ARM = "A2"


class Drowsiness:
    """All arms side by side; `active` names the arm whose onsets reach the driver."""

    def __init__(self, arms: dict[str, L1Params] | None = None, active: str = DEFAULT_ARM):
        self.arms = {k: L1Arm(p) for k, p in (arms or DEFAULT_ARMS).items()}
        self.active = active

    def step(self, t: float, face: bool, ema: float | None) -> dict[str, bool]:
        """Onset per arm for this frame (all arms always run)."""
        return {k: a.step(t, face, ema) for k, a in self.arms.items()}

    @property
    def share(self) -> float:
        return self.arms[self.active].share_now

    @property
    def threshold(self) -> float:
        return self.arms[self.active].p.share
