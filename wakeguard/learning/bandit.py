"""Learning (Thompson sampling): picks which of the four L1 arms suits a driver.
It can only choose among the measured arms; it cannot reach L2, L3 or mute."""
from __future__ import annotations

import math

import numpy as np

from wakeguard import config as C
from wakeguard.events.trips import alert_level
from wakeguard.rules.drowsiness import DEFAULT_ARMS

MIN_COUNT = 1e-3  # alpha and beta must stay above 0


def _valid(pair) -> bool:
    """Is this a usable [alpha, beta] pair?"""
    return (isinstance(pair, list) and len(pair) == 2
            and all(type(v) in (int, float) and math.isfinite(v) and v > 0 for v in pair))


class Bandit:
    """One Beta(alpha, beta) per arm: alpha counts good results, beta bad ones."""
    arms = tuple(DEFAULT_ARMS)

    def __init__(self, rng: np.random.Generator | None = None):
        self.post: dict[str, list[float]] = {a: list(C.RL_PRIOR[a]) for a in self.arms}  # arm -> [alpha, beta]
        self.updates = 0
        self.rng = rng or np.random.default_rng()

    @classmethod
    def from_dict(cls, state, rng: np.random.Generator | None = None) -> "Bandit":
        """Loads from a profile; damaged parts keep the starting values."""
        b = cls(rng)
        if isinstance(state, dict):
            arms = state.get("arms")
            if isinstance(arms, dict):
                b.post.update({a: list(arms[a]) for a in b.arms if _valid(arms.get(a))})
            if type(state.get("updates")) is int:
                b.updates = state["updates"]
        return b

    def to_dict(self) -> dict:
        return {"arms": {a: list(p) for a, p in self.post.items()}, "updates": self.updates}

    def _draws(self, n: int) -> np.ndarray:
        p = np.array([self.post[a] for a in self.arms], float)
        return self.rng.beta(p[:, 0], p[:, 1], size=(n, len(self.arms)))

    def sample(self) -> str:
        """Draws one value per arm; the highest wins."""
        return self.arms[int(self._draws(1)[0].argmax())]

    def probs(self, draws: int = C.RL_MC_DRAWS) -> dict[str, float]:
        """Chance of each arm being picked, estimated by repeated draws."""
        n = np.bincount(self._draws(draws).argmax(axis=1), minlength=len(self.arms))
        return {a: round(float(k) / draws, 4) for a, k in zip(self.arms, n)}

    def _add(self, rewards: dict, sign: int) -> None:
        """A reward r adds |r| to alpha if positive, to beta if negative."""
        for arm, r in rewards.items():
            if arm in self.post and r:
                i = 0 if r > 0 else 1
                self.post[arm][i] = max(self.post[arm][i] + sign * abs(r), MIN_COUNT)

    def update(self, rewards: dict) -> None:
        self._add(rewards, 1)
        self.updates += 1

    def revert(self, rewards: dict) -> None:
        """Undoes an update (the driver changed their answer)."""
        self._add(rewards, -1)
        self.updates = max(self.updates - 1, 0)


def _rewards(onsets, t0: float, t1: float, fired: float, silent: float) -> dict:
    """Reward per arm, by whether it fired between t0 and t1."""
    hit = {o[3:] for t, o in onsets if o.startswith("L1:") and t0 <= t <= t1}
    out = {a: fired if a in hit else silent for a in Bandit.arms}
    return {a: r for a, r in out.items() if r}


def review_rewards(onsets, t_alert: float, value: str) -> dict:
    """Rewards from a "correct"/"wrong" answer: which arms fired near that alert?"""
    fired, silent = C.RL_REWARD_REVIEW[value]
    return _rewards(onsets, t_alert - C.RL_WINDOW_S, t_alert + C.RL_WINDOW_S, fired, silent)


def closure_rewards(onsets, t: float) -> dict:
    """Rewards from an L2/L3 closure: which arms had warned before it?"""
    fired, silent = C.RL_REWARD_CLOSURE
    return _rewards(onsets, t - C.RL_WINDOW_S, t, fired, silent)


def parse_log(records: list[dict]) -> tuple[list, list]:
    """Trip log -> (L1 events of all arms, alerts in alert_id order)."""
    onsets, alerts = [], []
    active = records[0].get("active_arm") if records else None
    for r in records:
        if r.get("type") != "event":
            continue
        for o in r.get("events", []):
            if o.startswith("L1:"):
                onsets.append((r.get("t", 0.0), o))
            level = alert_level(o, active)
            if level is not None:
                alerts.append((r.get("t", 0.0), level))
    return onsets, alerts
