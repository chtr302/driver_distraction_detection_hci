"""Spoken demo director: reads each scene of the demo aloud (macOS `say`, Vietnamese voice) and moves on only when
the device shows the previous one happened, by polling the app's /api/status.

Why: a tester alone in the car cannot read a script while closing their eyes; the voice also lands in the phone
video as narration. Each scene's start is written to a markers file (wall clock) for editing the two videos.

    python -m lab.demo.director --url http://192.168.1.241:5051 --markers runs/demo/markers.csv
Dev machine only (needs macOS `say`).
"""
from __future__ import annotations

import argparse
import csv
import json
import subprocess
import time
import urllib.request
from pathlib import Path

VOICE = "Linh"
POLL_S = 0.3


class Director:
    def __init__(self, url: str, markers: Path, voice: str = VOICE):
        self.url, self.voice = url.rstrip("/"), voice
        self.seen: set[tuple[float, str]] = set()
        markers.parent.mkdir(parents=True, exist_ok=True)
        self.markers = open(markers, "w", newline="", encoding="utf-8")
        self.csv = csv.writer(self.markers)
        self.csv.writerow(["wall", "scene", "said"])

    def status(self) -> dict:
        try:
            with urllib.request.urlopen(f"{self.url}/api/status", timeout=2) as r:
                return json.loads(r.read())
        except OSError:
            return {}

    def say(self, scene: str, text: str) -> None:
        wall = time.strftime("%H:%M:%S")
        print(f"[{wall}] {scene}: {text}", flush=True)
        self.csv.writerow([wall, scene, text])
        self.markers.flush()
        subprocess.run(["say", "-v", self.voice, text], check=False)

    def new_events(self) -> list[str]:
        out = []
        for e in self.status().get("events", []):
            key = (e.get("t"), e.get("event"))
            if key not in self.seen:
                self.seen.add(key)
                out.append(e.get("event", ""))
        return out

    def wait(self, test, timeout: float) -> bool:
        end = time.monotonic() + timeout
        while time.monotonic() < end:
            if test(self.status()):
                return True
            time.sleep(POLL_S)
        return False

    def wait_event(self, name: str, timeout: float) -> bool:
        end = time.monotonic() + timeout
        while time.monotonic() < end:
            if any(ev == name for ev in self.new_events()):
                return True
            time.sleep(POLL_S)
        return False

    def calm(self, hold: float = 3.0, timeout: float = 30.0) -> None:
        """Wait until no L2/L3 is sounding, then a little more, so the next line is heard."""
        self.wait(lambda s: s.get("kind") not in ("microsleep", "sleep"), timeout)
        time.sleep(hold)

    def run(self) -> None:
        print("waiting for the app ...", flush=True)
        self.wait(lambda s: s.get("state") in ("CALIBRATING", "MONITORING"), 600)
        self.new_events()  # forget what happened before the director started

        self.say("1 hiệu chuẩn", "Hệ thống đã khởi động. Hãy nhìn thẳng về phía trước khoảng ba mươi giây để hiệu chuẩn.")
        self.wait(lambda s: s.get("state") == "MONITORING", 120)

        self.say("2 lái bình thường", "Hiệu chuẩn xong. Bây giờ ngồi lái bình thường, chớp mắt tự nhiên.")
        time.sleep(20)

        for attempt in range(2):
            self.say("3 L2", "Cảnh tiếp theo. Nhắm mắt khoảng hai giây rưỡi rồi mở ra, giữ đầu thẳng.")
            if self.wait_event("L2", 25):
                break
        self.calm()

        if self.status().get("muted") is True:  # already muted (e.g. the Settings default switch): nothing to wait for
            self.say("4 tắt tiếng", "Tiếng cảnh báo nhẹ đang tắt sẵn.")
        else:
            self.say("4 tắt tiếng", "Tốt. Ở trang chủ, thẻ thao tác, bấm nút tắt tiếng cảnh báo nhẹ. Không cúi đầu.")
            self.wait(lambda s: s.get("muted") is True, 40)
        time.sleep(1)
        for attempt in range(2):
            self.say("4 L3", "Đã tắt tiếng. Bây giờ nhắm mắt khoảng bốn giây.")
            if self.wait_event("L3", 25):
                break
        self.calm()

        self.say("5 bật tiếng", "Còi vẫn kêu dù đã tắt tiếng. Ở trang chủ, bấm nút bật lại tiếng cảnh báo nhẹ. Không cúi đầu.")
        self.wait(lambda s: s.get("muted") is False, 40)
        time.sleep(1)

        self.say("6 không thấy mặt", "Bây giờ rời khỏi ghế, ra khỏi khung hình.")
        self.wait_event("no_face", 45)
        time.sleep(2)
        self.say("6 quay lại", "Được rồi. Quay lại ghế.")
        self.wait(lambda s: s.get("face") is True, 40)
        time.sleep(4)

        self.say("7 gục đầu", "Cảnh hạn chế. Gục đầu xuống khoảng năm giây.")
        time.sleep(7)
        self.say("7 ngẩng lên", "Ngẩng lên.")
        time.sleep(3)

        self.say("8 kết thúc", "Cuối cùng, bấm kết thúc chuyến, mở lịch sử và đánh giá các cảnh báo.")
        self.wait(lambda s: s.get("state") and not s.get("trip_id"), 180)
        time.sleep(30)
        self.say("9 xong", "Hoàn thành. Cảm ơn.")
        self.markers.close()


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--url", default="http://192.168.1.241:5051")
    ap.add_argument("--markers", type=Path, default=Path("runs/demo/markers.csv"))
    ap.add_argument("--voice", default=VOICE)
    a = ap.parse_args()
    Director(a.url, a.markers, a.voice).run()


if __name__ == "__main__":
    main()
