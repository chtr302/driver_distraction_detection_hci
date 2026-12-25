"""Training crops for the GRU (training only).

Episode crops (sessions with frame targets: NTHU, own): 10 s; loss mask = target known, face found, and not in the
first WARMUP_S of the crop (the GRU state starts at 0 there, while at runtime it has been running for minutes).
Fatigue crops (UTA alert / drowsy videos): 60 s; one label per crop = the video label; scored frames = face found
and past WARMUP_FATIGUE_S.
Bag crops (v3, sessions with a bag_target: NTHU-18 weak sequences, SUST clips): 10 s; one label per crop, scored
frames = bag_mask, face found, not calibration, past WARMUP_S; sampled evenly over (source, label) groups so the many
SUST clips do not swamp NTHU, and drowsy / awake bags are balanced.
Augmentation, all per crop: noise, a constant baseline offset (calibration is never exact), left/right swap
(mirror: swap L/R pairs, negate yaw and roll), a dropped-face stretch (flag 0, features 0, as at runtime).
"""
from __future__ import annotations

import numpy as np

FPS = 12
EPISODE_S, FATIGUE_S = 10.0, 60.0
WARMUP_S, WARMUP_FATIGUE_S = 2.0, 5.0
LR_PAIRS = [(0, 1), (2, 3), (4, 5), (6, 7), (8, 9)]  # blendshape and EAR L/R pairs in FEATURE_NAMES
YAW, ROLL, FACE = 11, 12, 14
# per-feature scale of noise / offset, in input units: 8 blendshapes, 2 EAR, pitch yaw roll (deg), pitch rate, flag
NOISE = np.array([0.02] * 8 + [0.005] * 2 + [0.5] * 3 + [2.0, 0.0], np.float32)
OFFSET = np.array([0.03] * 8 + [0.01] * 2 + [2.0] * 3 + [0.0, 0.0], np.float32)


def scaler(sessions: list[dict]) -> tuple[np.ndarray, np.ndarray]:
    x = np.concatenate([s["x"][s["found"]] for s in sessions])
    mu, sd = x.mean(0), x.std(0)
    mu[FACE], sd[FACE] = 0.0, 1.0
    return mu.astype(np.float32), sd.astype(np.float32)


def augment(x: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    x = x.copy()
    f = x[:, FACE] > 0
    x[f] += rng.normal(0, 1, (f.sum(), x.shape[1])).astype(np.float32) * NOISE
    x[f] += rng.normal(0, 1, x.shape[1]).astype(np.float32) * OFFSET
    if rng.random() < 0.5:
        for a, b in LR_PAIRS:
            x[:, [a, b]] = x[:, [b, a]]
        x[:, [YAW, ROLL]] *= -1
    if rng.random() < 0.2:  # face lost for 0.5-3 s
        n = int(rng.uniform(0.5, 3.0) * FPS)
        i = rng.integers(0, max(1, len(x) - n))
        x[i:i + n] = 0.0
    return x


class Crops:
    def __init__(self, sessions: list[dict], seed: int = 0):
        self.rng = np.random.default_rng(seed)
        self.ep = [s for s in sessions if s["source"] != "uta" and np.any(s["target"] >= 0)]
        self.fa = [s for s in sessions if s["source"] == "uta" and not np.isnan(s["video_target"])]
        y = np.concatenate([s["target"][s["found"]] for s in self.ep]) if self.ep else np.array([0.0])
        y = y[~np.isnan(y)]
        self.pos_weight = float((y == 0).sum() / max(1, (y == 1).sum()))  # balanced episode loss
        # sample sessions in proportion to their scored length
        self.ep_w = np.array([np.sum(~np.isnan(s["target"])) for s in self.ep], float)
        self.ep_w /= self.ep_w.sum() if len(self.ep) else 1
        # fatigue: balance alert / drowsy videos
        yv = np.array([s["video_target"] for s in self.fa])
        self.fa_w = np.where(yv == 1, 1 / max(1, (yv == 1).sum()), 1 / max(1, (yv == 0).sum()))
        self.fa_w /= self.fa_w.sum() if len(self.fa) else 1

    def _crop(self, s: dict, n: int) -> tuple[int, int]:
        i = int(self.rng.integers(0, max(1, len(s["t_ms"]) - n)))
        return i, min(len(s["t_ms"]), i + n)

    def episode(self, batch: int, aug: bool = True):
        """x (B, T, 15), y (B, T), mask (B, T)."""
        n = int(EPISODE_S * FPS)
        xs, ys, ms = [], [], []
        for k in self.rng.choice(len(self.ep), batch, p=self.ep_w):
            s = self.ep[k]
            a, b = self._crop(s, n)
            x = s["x"][a:b].astype(np.float32)
            x = augment(x, self.rng) if aug else x
            y = s["target"][a:b]
            m = ~np.isnan(y) & (x[:, FACE] > 0)
            m[: int(WARMUP_S * FPS)] = False
            xs.append(_pad(x, n)), ys.append(_pad(np.nan_to_num(y), n)), ms.append(_pad(m, n))
        return np.stack(xs), np.stack(ys).astype(np.float32), np.stack(ms)

    def fatigue(self, batch: int, aug: bool = True):
        """x (B, T, 15), y (B,), mask (B, T)."""
        n = int(FATIGUE_S * FPS)
        xs, ys, ms = [], [], []
        for k in self.rng.choice(len(self.fa), batch, p=self.fa_w):
            s = self.fa[k]
            a, b = self._crop(s, n)
            x = s["x"][a:b].astype(np.float32)
            x = augment(x, self.rng) if aug else x
            m = (x[:, FACE] > 0) & ~s["calib"][a:b]
            m[: int(WARMUP_FATIGUE_S * FPS)] = False
            xs.append(_pad(x, n)), ys.append(s["video_target"]), ms.append(_pad(m, n))
        return np.stack(xs), np.array(ys, np.float32), np.stack(ms)


class Bags:
    def __init__(self, sessions: list[dict], seed: int = 0):
        self.rng = np.random.default_rng(seed + 7)
        self.bags = [s for s in sessions if not np.isnan(s.get("bag_target", np.nan)) and not s["calib"].all()]
        groups: dict = {}
        for i, s in enumerate(self.bags):
            groups.setdefault((s["source"], s["bag_target"]), []).append(i)
        w = np.zeros(len(self.bags))
        for idx in groups.values():
            w[idx] = 1 / (len(groups) * len(idx))
        self.w = w / w.sum() if len(self.bags) else w
        self.groups = {f"{k[0]}:{int(k[1])}": len(v) for k, v in sorted(groups.items())}

    def sample(self, batch: int, aug: bool = True):
        """x (B, T, 15), y (B,), mask (B, T)."""
        n = int(EPISODE_S * FPS)
        xs, ys, ms = [], [], []
        for k in self.rng.choice(len(self.bags), batch, p=self.w):
            s = self.bags[k]
            i = int(self.rng.integers(0, max(1, len(s["t_ms"]) - n)))
            a, b = i, min(len(s["t_ms"]), i + n)
            x = s["x"][a:b].astype(np.float32)
            x = augment(x, self.rng) if aug else x
            m = s["bag_mask"][a:b] & (x[:, FACE] > 0) & ~s["calib"][a:b]
            m[: int(WARMUP_S * FPS)] = False
            xs.append(_pad(x, n)), ys.append(s["bag_target"]), ms.append(_pad(m, n))
        return np.stack(xs), np.array(ys, np.float32), np.stack(ms)


def _pad(v: np.ndarray, n: int) -> np.ndarray:
    if len(v) >= n:
        return v[:n]
    return np.concatenate([v, np.zeros((n - len(v),) + v.shape[1:], v.dtype)])
