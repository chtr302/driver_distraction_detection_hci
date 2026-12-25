"""Turns a Command into LED colour and buzzer sound.
GpioDriver drives the Pi's pins; MockDriver only records, for tests and laptops."""
from __future__ import annotations

import threading
import time
from pathlib import Path

from wakeguard import config as C
from wakeguard.console import say
from wakeguard.io.patterns import CHIMES, CONTINUOUS, Pattern

PI_MODEL = Path("/proc/device-tree/model")  # exists on a Raspberry Pi
LED_RGB = {"off": (False, False, False), "green": (False, True, False), "blue": (False, False, True),
           "yellow": (True, True, False), "red": (True, False, False), "white": (True, True, True)}


class MockDriver:
    """Records every change instead of driving pins."""

    def __init__(self):
        self.log: list[tuple[float, str, object]] = []
        self.led = "off"
        self.buzzer = False

    def set_led(self, t: float, color: str) -> None:
        if color != self.led:
            self.led = color
            self.log.append((t, "led", color))

    def set_buzzer(self, t: float, on: bool) -> None:
        if on != self.buzzer:
            self.buzzer = on
            self.log.append((t, "buzzer", on))

    def close(self) -> None:
        self.set_buzzer(time.monotonic(), False)


class GpioDriver:
    """RGB LED (LOW = on) and buzzer (HIGH = on) on the Pi."""

    def __init__(self, buzzer_active_high: bool | None = None):
        import RPi.GPIO as GPIO
        self.G = GPIO
        GPIO.setmode(GPIO.BCM)
        GPIO.setwarnings(False)
        self.pins = {"r": C.GPIO_LED_RED, "g": C.GPIO_LED_GREEN, "b": C.GPIO_LED_BLUE, "buzzer": C.GPIO_BUZZER}
        high = C.BUZZER_ACTIVE_HIGH if buzzer_active_high is None else buzzer_active_high
        self.active_high = {"r": False, "g": False, "b": False, "buzzer": high}
        for key, pin in self.pins.items():
            GPIO.setup(pin, GPIO.OUT, initial=self._level(key, False))
        self.led, self.buzzer = "off", False

    def _level(self, key: str, on: bool):
        return self.G.HIGH if on == self.active_high[key] else self.G.LOW

    def _out(self, key: str, on: bool) -> None:
        self.G.output(self.pins[key], self._level(key, on))

    def set_led(self, t: float, color: str) -> None:
        if color != self.led:
            r, g, b = LED_RGB[color]
            self._out("r", r)
            self._out("g", g)
            self._out("b", b)
            self.led = color

    def set_buzzer(self, t: float, on: bool) -> None:
        if on != self.buzzer:
            self._out("buzzer", on)
            self.buzzer = on

    def close(self) -> None:
        for key in self.pins:
            self._out(key, False)
        self.G.cleanup()


class MissingDriver(MockDriver):
    """The Pi's pins could not be opened: the program runs on, but the self-test fails."""


def on_pi() -> bool:
    """Is this a Raspberry Pi?"""
    try:
        return "Raspberry Pi" in PI_MODEL.read_text(errors="replace")
    except OSError:
        return False


def default_driver():
    """GPIO on the Pi, the mock on other computers."""
    try:
        return GpioDriver()
    except Exception as e:  # noqa: BLE001
        if not on_pi():
            return MockDriver()
        say(f"LED/buzzer pins not opened: {type(e).__name__}: {e}")
        return MissingDriver()


class Annunciator:
    """Keeps the current LED colour and buzzer rhythm going on its own thread."""
    def __init__(self, driver=None):
        self.driver = driver if driver is not None else default_driver()
        self._lock = threading.Lock()
        self._cont_name = "silent"
        self._cont: Pattern | None = None
        self._cont_start = 0.0
        self._chime: Pattern | None = None
        self._chime_start = 0.0
        self._thread: threading.Thread | None = None
        self._stop = threading.Event()
        self._last_update: float | None = None
        self._abandoned = False

    def update(self, t: float, cmd, muted: bool = False) -> None:
        """Applies one command. Mute has no effect when cmd.mutable is False."""
        name = cmd.pattern
        if muted and cmd.mutable:
            name = "silent"
        with self._lock:
            self._last_update, self._abandoned = t, False
            self.driver.set_led(t, cmd.led)
            if name != self._cont_name:
                self._cont_name, self._cont, self._cont_start = name, CONTINUOUS[name], t
            if cmd.chime is not None and not (muted and cmd.mutable and cmd.chime == "l1"):
                self._chime, self._chime_start = CHIMES[cmd.chime], t
            self._tick_locked(t)

    def chime(self, t: float, name: str) -> None:
        """Plays a one-time sound."""
        with self._lock:
            self._chime, self._chime_start = CHIMES[name], t
            self._tick_locked(t)

    def tick(self, t: float) -> bool:
        with self._lock:
            return self._tick_locked(t)

    def watch(self, t: float) -> None:
        """If the main loop hangs, shows the fault by itself (a sounding L3 goes on for L3_STALL_HOLD_S)."""
        with self._lock:
            if self._last_update is None or self._abandoned:
                return
            if t - self._last_update <= (C.L3_STALL_HOLD_S if self._cont_name == "sleep" else C.LOOP_STALL_S):
                return
            self._abandoned = True
            self._cont_name, self._cont, self._cont_start = "silent", None, t
            self._chime, self._chime_start = CHIMES["fault"], t
            self.driver.set_led(t, "white")

    def _tick_locked(self, t: float) -> bool:
        """Sets the buzzer for this moment; a repeating alarm beats a one-time sound."""
        if self._cont is not None:
            self._chime = None
            on = bool(self._cont.is_on(t - self._cont_start))
        elif self._chime is not None:
            s = self._chime.is_on(t - self._chime_start)
            if s is None:
                self._chime = None
                on = False
            else:
                on = s
        else:
            on = False
        self.driver.set_buzzer(t, on)
        return on

    @property
    def sounding(self) -> str:
        return self._cont_name

    # --- live ---
    def self_test(self, clock=time.monotonic) -> bool:
        """Shows each LED colour and beeps once. False if the driver raises an error."""
        if isinstance(self.driver, MissingDriver):
            return False
        try:
            for color in ("red", "green", "blue", "off"):
                self.driver.set_led(clock(), color)
                time.sleep(0.15)
            self.chime(clock(), "self_test")
            return True
        except Exception:  # noqa: BLE001
            return False

    def start(self, clock=time.monotonic, period_s: float = 0.01) -> None:
        """Runs watch() and tick() every 10 ms."""
        def run():
            while not self._stop.is_set():
                now = clock()
                self.watch(now)
                self.tick(now)
                self._stop.wait(period_s)
        self._thread = threading.Thread(target=run, daemon=True, name="annunciator")
        self._thread.start()

    def close(self) -> None:
        """Silence and LED off."""
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout=1)
        try:
            with self._lock:
                self.driver.set_buzzer(0.0, False)
                self.driver.set_led(0.0, "off")
        finally:
            self.driver.close()
