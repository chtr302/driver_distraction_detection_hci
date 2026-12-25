"""Power supply and chip temperature of the Pi, for the device check page only: no effect on the alerts."""
from __future__ import annotations

import re
import shutil
import subprocess
import threading
import time
from collections.abc import Callable

UNDERVOLT_NOW, UNDERVOLT_SEEN = 1 << 0, 1 << 16         # bits of `vcgencmd get_throttled`
SLOWED_NOW = 1 << 1 | 1 << 2                            # clock capped or throttled
HEAT_OR_SLOWED_SEEN = 1 << 3 | 1 << 17 | 1 << 18 | 1 << 19
TEMP_WARN_C, TEMP_BAD_C = 70.0, 80.0
POLL_S = 5.0


def assess(bits: int, temp_c: float) -> tuple[str, str]:
    """(status, text) for the device page. "Seen" = since the Pi was switched on."""
    temp = f"{temp_c:.0f} °C"
    if bits & UNDERVOLT_NOW:
        return "fail", f"Nguồn đang yếu, {temp}: kiểm tra cục nguồn và cáp"
    if temp_c >= TEMP_BAD_C:
        return "fail", f"Quá nóng, {temp}: để thiết bị nơi thoáng"
    if bits & SLOWED_NOW:
        return "fail", f"Pi đang bị giảm tốc, {temp}"
    if bits & UNDERVOLT_SEEN:
        return "warn", f"Nguồn từng yếu từ lúc bật máy, hiện đã ổn, {temp}"
    if temp_c >= TEMP_WARN_C or bits & HEAT_OR_SLOWED_SEEN:
        return "warn", f"Đang nóng hoặc từng bị giảm tốc, {temp}"
    return "ok", f"Nguồn ổn, {temp}"


def read() -> tuple[int, float] | None:
    """Asks the Pi firmware; None if it does not answer."""
    try:
        out = [subprocess.run(["vcgencmd", what], capture_output=True, text=True, timeout=2).stdout
               for what in ("get_throttled", "measure_temp")]
    except (OSError, subprocess.SubprocessError):
        return None
    bits, temp = re.search(r"throttled=(0x[0-9a-fA-F]+)", out[0]), re.search(r"temp=([0-9.]+)", out[1])
    return (int(bits[1], 16), float(temp[1])) if bits and temp else None


def watch(report: Callable[[str, str], None]) -> bool:
    """Reports every POLL_S from its own thread, so the camera loop never waits. False: not on a Pi."""
    if shutil.which("vcgencmd") is None:
        return False

    def loop() -> None:
        while True:
            got = read()
            if got:
                report(*assess(*got))
            time.sleep(POLL_S)

    threading.Thread(target=loop, name="power", daemon=True).start()
    return True
