"""Alert outputs: RGB LED + buzzer, all active-low (LOW = on).

Each level has its own buzzer rhythm, because a driver with closed eyes cannot see the LED and must tell the
levels apart by sound. Mute silences only the warning: the critical alert always sounds (safety thresholds
are never disabled, CLAUDE.md).
"""
import threading

try:
    import RPi.GPIO as GPIO
    GPIO_AVAILABLE = True
except ImportError:
    GPIO_AVAILABLE = False

from wakeguard.config import (
    GPIO_LED_RED, GPIO_LED_GREEN,
    GPIO_LED_BLUE, GPIO_BUZZER
)

# (on_s, off_s) repeated while the level holds
BUZZER_PATTERNS = {
    0: None,                 # safe: silent
    1: ((0.15, 1.85),),      # warning: one short beep every 2 s
    2: ((0.25, 0.15),),      # critical: fast beeping, 2.5 per second, cannot be muted
}


class FeedbackHAL:
    def __init__(self):
        self.current_level = -1  # để theo dõi sự thay đổi
        self.muted = False
        self._wake = threading.Event()
        self._stop = threading.Event()
        if GPIO_AVAILABLE:
            GPIO.setmode(GPIO.BCM)
            GPIO.setwarnings(False)
            self.pins = [GPIO_LED_RED, GPIO_LED_GREEN, GPIO_LED_BLUE, GPIO_BUZZER]
            for pin in self.pins:
                # TẤT CẢ Active Low: Khởi tạo HIGH để TẮT
                GPIO.setup(pin, GPIO.OUT, initial=GPIO.HIGH)
            self._thread = threading.Thread(target=self._buzzer_loop, daemon=True)
            self._thread.start()

    def set_calibration_mode(self, active: bool):
        if not GPIO_AVAILABLE: return
        if active:
            self._set_leds(red=False, green=False, blue=True)
        else:
            self.trigger(0)

    def trigger(self, level: int, muted: bool = False):
        if not GPIO_AVAILABLE: return
        # Chỉ ghi đè GPIO nếu trạng thái thay đổi để tiết kiệm tài nguyên
        if level == self.current_level and muted == self.muted:
            return
        self.current_level, self.muted = level, muted

        if level == 0:
            # Safe: Green ON
            self._set_leds(red=False, green=True, blue=False)
        elif level == 1:
            # Warning: Red + Green = Yellow
            self._set_leds(red=True, green=True, blue=False)
        elif level == 2:
            # Critical: Red
            self._set_leds(red=True, green=False, blue=False)
        self._wake.set()  # restart the rhythm now, not at the end of the current beep

    def _pattern(self):
        if self.muted and self.current_level == 1:
            return None
        return BUZZER_PATTERNS.get(self.current_level)

    def _buzzer_loop(self):
        while not self._stop.is_set():
            self._wake.clear()
            pattern = self._pattern()
            if pattern is None:
                self._buzzer(False)
                self._wake.wait()
                continue
            for on_s, off_s in pattern:
                self._buzzer(True)
                if self._wake.wait(on_s):
                    break
                self._buzzer(False)
                if self._wake.wait(off_s):
                    break
        self._buzzer(False)

    def _buzzer(self, on: bool):
        GPIO.output(GPIO_BUZZER, GPIO.LOW if on else GPIO.HIGH)

    def _set_leds(self, red: bool, green: bool, blue: bool):
        """
        Logic Active Low cho toàn bộ linh kiện:
        True (Bật) -> LOW (0V)
        False (Tắt) -> HIGH (3.3V)
        """
        GPIO.output(GPIO_LED_RED, GPIO.LOW if red else GPIO.HIGH)
        GPIO.output(GPIO_LED_GREEN, GPIO.LOW if green else GPIO.HIGH)
        GPIO.output(GPIO_LED_BLUE, GPIO.LOW if blue else GPIO.HIGH)

    def cleanup(self):
        if GPIO_AVAILABLE:
            self._stop.set()
            self._wake.set()
            self._thread.join(timeout=1)
            for pin in self.pins:
                GPIO.output(pin, GPIO.HIGH)
            GPIO.cleanup()
