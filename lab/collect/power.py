"""Pi power health from `vcgencmd`, polled in a thread so the capture loop never waits on a subprocess.

Without vcgencmd (laptop) the monitor reports unavailable. `--power-file` feeds it from a text file
("0x50005 62.5") to exercise the warnings off the Pi.
"""
from __future__ import annotations

import re
import shutil
import subprocess
import threading
from pathlib import Path
from typing import Callable

# get_throttled bits (Raspberry Pi documentation)
UNDERVOLT_NOW, FREQ_CAPPED_NOW, THROTTLED_NOW, SOFT_TEMP_NOW = 1 << 0, 1 << 1, 1 << 2, 1 << 3
UNDERVOLT_SEEN, FREQ_CAPPED_SEEN, THROTTLED_SEEN, SOFT_TEMP_SEEN = 1 << 16, 1 << 17, 1 << 18, 1 << 19
TEMP_WARN_C, TEMP_BAD_C = 70.0, 80.0
POLL_S = 2.0

UNAVAILABLE = {"available": False, "level": "unknown", "raw": None, "undervolt_now": False, "undervolt_seen": False,
               "throttled_now": False, "temp_c": None, "message": ""}


def assess(raw: int, temp_c: float | None) -> dict:
    undervolt_now = bool(raw & UNDERVOLT_NOW)
    throttled_now = bool(raw & (THROTTLED_NOW | FREQ_CAPPED_NOW))
    undervolt_seen = bool(raw & UNDERVOLT_SEEN)
    hot = temp_c or 0.0
    if undervolt_now:
        level, message = "bad", "Nguồn đang yếu. Kiểm tra cục nguồn 5 V 3 A và cáp, data thu lúc này có thể lỗi."
    elif throttled_now or hot >= TEMP_BAD_C:
        level, message = "bad", "Pi đang bị giảm tốc vì nguồn hoặc nhiệt. FPS sẽ giảm."
    elif undervolt_seen:
        level, message = "warn", "Nguồn đã từng yếu từ lần bật máy này, hiện đã ổn. Nên kiểm tra cục nguồn và cáp."
    elif raw & (SOFT_TEMP_NOW | THROTTLED_SEEN | FREQ_CAPPED_SEEN | SOFT_TEMP_SEEN) or hot >= TEMP_WARN_C:
        level, message = "warn", "Pi đang nóng hoặc đã từng bị giảm tốc. Để Pi nơi thoáng."
    else:
        level, message = "ok", ""
    return {"available": True, "level": level, "raw": hex(raw), "undervolt_now": undervolt_now,
            "undervolt_seen": undervolt_seen, "throttled_now": throttled_now, "temp_c": temp_c, "message": message}


def _read_vcgencmd() -> tuple[int, float | None] | None:
    try:
        out = subprocess.run(["vcgencmd", "get_throttled"], capture_output=True, text=True, timeout=2).stdout
        temp = subprocess.run(["vcgencmd", "measure_temp"], capture_output=True, text=True, timeout=2).stdout
    except (OSError, subprocess.TimeoutExpired):
        return None
    raw = re.search(r"0x[0-9a-fA-F]+", out)
    t = re.search(r"([0-9.]+)'C", temp)
    return (int(raw.group(), 16), float(t.group(1)) if t else None) if raw else None


def file_reader(path: Path) -> Callable[[], tuple[int, float | None] | None]:
    def read():
        try:
            parts = path.read_text().split()
            return int(parts[0], 16), float(parts[1]) if len(parts) > 1 else None
        except (OSError, ValueError, IndexError):
            return None
    return read


class PowerMonitor:
    def __init__(self, read: Callable[[], tuple[int, float | None] | None] | None = None, poll_s: float = POLL_S):
        if read is None and shutil.which("vcgencmd"):
            read = _read_vcgencmd
        self._read, self.poll_s = read, poll_s
        self.latest = dict(UNAVAILABLE)
        self.on_sample: Callable[[dict], None] | None = None
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._run, daemon=True)

    def _run(self) -> None:
        while not self._stop.is_set():
            got = self._read() if self._read else None
            self.latest = assess(*got) if got else dict(UNAVAILABLE)
            if got and self.on_sample:
                self.on_sample(self.latest)
            self._stop.wait(self.poll_s)

    def start(self) -> None:
        self._thread.start()

    def stop(self) -> None:
        self._stop.set()
