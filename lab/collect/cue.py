"""Buzzer cues for the subject (who cannot see a screen with eyes closed).

Drives the active-low buzzer with `pinctrl` (no Python GPIO library needed, works on Trixie).
Without pinctrl (laptop) it is a no-op. Beeps run in a thread so the capture loop never waits.
"""
from __future__ import annotations

import shutil
import subprocess
import threading
import time

from wakeguard.config import GPIO_BUZZER

PATTERNS = {
    "step": [(0.12, 0.0)],                    # 1 short: switch to the next action
    "stage_end": [(0.12, 0.15), (0.12, 0.0)], # 2 short: stage done
    "session_end": [(0.8, 0.0)],              # 1 long: session done
    "countdown": [(0.05, 0.0)],               # tick
}


class Cue:
    def __init__(self, gpio: int | None = GPIO_BUZZER):
        self.gpio = gpio if (gpio is not None and shutil.which("pinctrl")) else None
        self._lock = threading.Lock()
        if self.gpio is not None:
            self._set(False)

    @property
    def available(self) -> bool:
        return self.gpio is not None

    def _set(self, on: bool) -> None:
        subprocess.run(["pinctrl", "set", str(self.gpio), "op", "dl" if on else "dh"], check=False)

    def _play(self, pattern) -> None:
        with self._lock:
            for on_s, off_s in pattern:
                self._set(True)
                time.sleep(on_s)
                self._set(False)
                time.sleep(off_s)

    def play(self, name: str) -> None:
        if self.gpio is None:
            return
        threading.Thread(target=self._play, args=(PATTERNS[name],), daemon=True).start()
