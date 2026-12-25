"""Power and temperature on the device check page: shown, never guessed, never in the way of the camera loop."""
from __future__ import annotations

import subprocess
import threading
import time

import pytest

from wakeguard.io import power
from wakeguard.web.state import Shared


def row(sh: Shared) -> dict:
    return next(r for r in sh.device() if r["id"] == "power")


@pytest.mark.parametrize("bits, temp, status", [
    (0x0, 57.0, "ok"), (0x0, 69.9, "ok"), (0x0, 70.0, "warn"), (0x0, 80.0, "fail"),
    (0x50000, 45.0, "warn"),   # seen on our Pi with the lamps on its supply
    (0x50005, 45.0, "fail"), (0x4, 60.0, "fail"), (0x80000, 50.0, "warn"),
])
def test_assess(bits, temp, status):
    got, text = power.assess(bits, temp)
    assert got == status and f"{temp:.0f} °C" in text


def fake_run(throttled: str, temp: str):
    def run(cmd, **kw):
        return subprocess.CompletedProcess(cmd, 0, stdout=throttled if cmd[1] == "get_throttled" else temp)
    return run


def test_read_parses_the_firmware_answer(monkeypatch):
    monkeypatch.setattr(power.subprocess, "run", fake_run("throttled=0x50000\n", "temp=48.3'C\n"))
    assert power.read() == (0x50000, 48.3)


def test_read_gives_none_when_the_firmware_does_not_answer(monkeypatch):
    monkeypatch.setattr(power.subprocess, "run", fake_run("VCHI initialization failed\n", ""))
    assert power.read() is None

    def hang(cmd, **kw):
        raise subprocess.TimeoutExpired(cmd, 2)
    monkeypatch.setattr(power.subprocess, "run", hang)
    assert power.read() is None


def test_not_on_a_pi_stays_unknown(monkeypatch):
    monkeypatch.setattr(power.shutil, "which", lambda _: None)
    sh = Shared()
    assert power.watch(sh.set_power) is False
    assert row(sh)["status"] == "unknown"


def test_watch_does_not_block_and_reaches_the_page(monkeypatch):
    monkeypatch.setattr(power.shutil, "which", lambda _: "/usr/bin/vcgencmd")
    go = threading.Event()
    monkeypatch.setattr(power, "read", lambda: go.wait(5) and (0, 51.0))
    sh = Shared()
    t = time.monotonic()
    assert power.watch(sh.set_power) is True
    assert time.monotonic() - t < 1.0 and row(sh)["status"] == "unknown"  # vcgencmd still busy
    go.set()
    end = time.monotonic() + 3
    while row(sh)["status"] == "unknown" and time.monotonic() < end:
        time.sleep(0.01)
    assert row(sh) == {"id": "power", "status": "ok", "detail": "Nguồn ổn, 51 °C"}


def test_an_old_reading_is_not_shown_as_current(monkeypatch):
    sh = Shared()
    sh.set_power("ok", "Nguồn ổn, 51 °C")
    now = time.monotonic()
    monkeypatch.setattr("wakeguard.web.state.time.monotonic", lambda: now + Shared.POWER_MAX_AGE_S + 1)
    assert row(sh)["status"] == "unknown"
