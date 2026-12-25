"""GpioDriver pin levels without a Pi: a fake RPi.GPIO records every level written.

Why: the buzzer moved behind a MOSFET module (HIGH = sound) while the RGB LED stays active-low. A wrong level means
a buzzer that sounds whenever there is no alert, and stays silent during one.
"""
import sys
import types

import pytest


class FakeGPIO(types.ModuleType):
    BCM, OUT, HIGH, LOW = "BCM", "OUT", 1, 0

    def __init__(self):
        super().__init__("RPi.GPIO")
        self.level: dict[int, int] = {}
        self.cleaned = False

    def setmode(self, mode): pass
    def setwarnings(self, flag): pass
    def setup(self, pin, mode, initial): self.level[pin] = initial
    def output(self, pin, value): self.level[pin] = value
    def cleanup(self): self.cleaned = True


@pytest.fixture
def gpio(monkeypatch):
    fake = FakeGPIO()
    pkg = types.ModuleType("RPi")
    pkg.GPIO = fake
    monkeypatch.setitem(sys.modules, "RPi", pkg)
    monkeypatch.setitem(sys.modules, "RPi.GPIO", fake)
    return fake


def pins():
    from wakeguard import config as C
    return C.GPIO_LED_RED, C.GPIO_LED_GREEN, C.GPIO_LED_BLUE, C.GPIO_BUZZER


def test_default_is_mosfet_buzzer():
    from wakeguard import config as C
    assert C.BUZZER_ACTIVE_HIGH is True


def test_active_high_buzzer_starts_silent_and_sounds_high(gpio):
    from wakeguard.io.hal import GpioDriver
    r, g, b, bz = pins()
    d = GpioDriver(buzzer_active_high=True)
    assert gpio.level == {r: 1, g: 1, b: 1, bz: 0}          # LEDs off (HIGH), buzzer silent (LOW)
    d.set_buzzer(0.0, True)
    assert gpio.level[bz] == 1
    d.set_buzzer(0.1, False)
    assert gpio.level[bz] == 0
    d.set_led(0.2, "red")
    assert (gpio.level[r], gpio.level[g], gpio.level[b]) == (0, 1, 1)   # LED stays active-low
    d.set_buzzer(0.3, True)
    d.close()
    assert gpio.level == {r: 1, g: 1, b: 1, bz: 0} and gpio.cleaned


def test_active_low_buzzer_still_supported(gpio):
    from wakeguard.io.hal import GpioDriver
    *_, bz = pins()
    d = GpioDriver(buzzer_active_high=False)
    assert gpio.level[bz] == 1
    d.set_buzzer(0.0, True)
    assert gpio.level[bz] == 0
    d.close()
    assert gpio.level[bz] == 1
