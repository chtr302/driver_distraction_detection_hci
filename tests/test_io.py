"""Buzzer/LED behaviour on a recording driver, with exact times (no hardware).
States are checked in the middle of each beat, so float rounding at the edges does not matter."""
from __future__ import annotations

from wakeguard.io.hal import Annunciator, MockDriver
from wakeguard.io.patterns import CHIMES, CONTINUOUS
from wakeguard.rules.arbiter import Command

DT = 0.01


def run(cmds, seconds, muted=False):
    """cmds: list of (t, Command). Ticks every 10 ms; returns (driver, {t: buzzer state})."""
    d = MockDriver()
    a = Annunciator(d)
    pending = sorted(cmds, key=lambda c: c[0])
    state = {}
    for i in range(int(round(seconds / DT)) + 1):
        t = round(i * DT, 6)
        while pending and pending[0][0] <= t + 1e-9:
            a.update(t, pending.pop(0)[1], muted)
        state[round(t, 2)] = a.tick(t)
    return d, state


def at(state, *ts):
    return [state[round(t, 2)] for t in ts]


def signature(p, seconds=3.0):
    return tuple(bool(p.is_on(i * DT + DT / 2)) for i in range(int(seconds / DT)))


def test_every_pattern_sounds_different():
    pats = {**{k: v for k, v in CONTINUOUS.items() if v}, **CHIMES}
    sigs = {n: signature(p) for n, p in pats.items()}
    assert len(set(sigs.values())) == len(sigs)


def test_l1_chime_is_three_beeps_once():
    _, s = run([(0.0, Command("drowsy", "yellow", chime="l1"))], 3.0)
    assert at(s, 0.05, 0.15, 0.25, 0.35, 0.45) == [True, False, True, False, True]
    assert not any(at(s, *[0.55 + 0.1 * k for k in range(20)]))


def test_l1_chime_muted_is_silent_but_led_yellow():
    d, s = run([(0.0, Command("drowsy", "yellow", chime="l1"))], 1.0, muted=True)
    assert not any(s.values()) and d.led == "yellow"


def test_microsleep_sounds_when_muted():
    _, s = run([(0.0, Command("microsleep", "red", "microsleep", mutable=False))], 1.0, muted=True)
    assert at(s, 0.1, 0.3, 0.5, 0.7) == [True, False, True, False]


def test_mutable_continuous_is_silenced_by_mute():
    _, s = run([(0.0, Command("distracted", "yellow", "distraction", mutable=True))], 1.0, muted=True)
    assert not any(s.values())


def test_sleep_is_continuous_until_command_changes():
    _, s = run([(0.0, Command("sleep", "red", "sleep", mutable=False)), (2.0, Command("ok", "green"))], 3.0)
    assert all(at(s, *[0.05 + 0.1 * k for k in range(19)])) and not any(at(s, 2.05, 2.5, 2.95))


def test_chime_is_dropped_while_a_continuous_alarm_sounds():
    cmds = [(0.0, Command("microsleep", "red", "microsleep", mutable=False)),
            (0.1, Command("microsleep", "red", "microsleep", chime="notice", mutable=False))]
    _, s = run(cmds, 1.0)
    assert at(s, 0.3, 0.7) == [False, False]  # off-beats of the microsleep rhythm: the chime did not fill them


def test_new_rhythm_starts_on_its_first_beat():
    _, s = run([(0.0, Command("microsleep", "red", "microsleep", mutable=False)),
                (0.30, Command("sleep", "red", "sleep", mutable=False))], 1.0)
    assert at(s, 0.29, 0.31, 0.5, 0.9) == [False, True, True, True]


def test_led_follows_command():
    d, _ = run([(0.0, Command("ok", "green")), (0.5, Command("fault", "white", chime="fault"))], 1.0)
    assert [v for _, w, v in d.log if w == "led"] == ["green", "white"]
