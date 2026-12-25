"""Picks one command per frame, so two alerts never fight over the LED and buzzer.

Priority: L3 > L2 > fault > standby > distraction > no face > L1 > yawn > degraded > calibrating > ok."""
from __future__ import annotations

from dataclasses import dataclass, field

from wakeguard import config as C
from wakeguard.state_machine import State

EPS = 1e-6


@dataclass
class Command:
    """What the LED, buzzer and screen should do now."""
    kind: str                 # ok, drowsy, microsleep, sleep, fault, ... (see Arbiter.step)
    led: str                  # green | blue | yellow | red | white
    pattern: str = "silent"   # repeats: silent | distraction | microsleep | sleep
    chime: str | None = None  # once: l1 | yawn | notice | fault
    message: str = ""
    mutable: bool = True      # False: still sounds when muted
    events: list[str] = field(default_factory=list)


class Arbiter:
    def __init__(self):
        self._l1_until = float("-inf")
        self._yawn_until = float("-inf")
        self._yawn_n = 0
        self._last_no_face_beep = float("-inf")
        self._in_fault = False
        self._last_fault_beep = float("-inf")

    def acknowledge_l1(self) -> None:
        """The driver pressed "acknowledge": clears the L1 and yawn messages."""
        self._l1_until = float("-inf")
        self._yawn_until = float("-inf")

    def step(self, t: float, state: State, *, l2l3_level: int = 0, unresponsive: bool = False,
             distracted: bool = False, l1_onset: bool = False, no_face_onset: bool = False,
             no_face: bool = False, slow: bool = False, muted: bool = False, yawn_onset: int = 0,
             outputs_broken: bool = False) -> Command:
        """Goes down the priority list; the first match wins. yawn_onset: yawn count of a new alert, else 0."""
        if l1_onset:
            self._l1_until = t + C.L1_DISPLAY_S
        if yawn_onset:
            self._yawn_until, self._yawn_n = t + C.YAWN_DISPLAY_S, yawn_onset
        l1_on = t < self._l1_until - EPS
        yawn_on = t < self._yawn_until - EPS

        if state != State.FAULT:
            self._in_fault = False

        if l2l3_level == 3:
            msg = "NGỦ GẬT! DỪNG XE NGAY" + (" (không phản hồi)" if unresponsive else "")
            return Command("sleep", "red", "sleep", message=msg, mutable=False)
        if l2l3_level == 2:
            return Command("microsleep", "red", "microsleep", message="Nhắm mắt quá lâu! Mở mắt ra", mutable=False)
        if state == State.FAULT:
            chime = None
            if not self._in_fault and t - self._last_fault_beep >= C.FAULT_BEEP_EVERY_S - EPS:
                chime, self._last_fault_beep = "fault", t
            self._in_fault = True
            msg = ("Lỗi đèn hoặc còi: hệ thống KHÔNG cảnh báo được, hãy khởi động lại" if outputs_broken
                   else "Lỗi camera: hệ thống KHÔNG giám sát được")
            return Command("fault", "white", chime=chime, message=msg)
        if state == State.STANDBY:
            return Command("standby", "blue", message="Chưa giám sát. Bấm “Bắt đầu chuyến” khi đã ngồi vào ghế lái")
        if distracted:
            return Command("distracted", "yellow", "distraction", message="Nhìn về phía đường", mutable=False)
        if no_face:
            chime = None
            if no_face_onset and t - self._last_no_face_beep >= C.NO_FACE_BEEP_EVERY_S - EPS:
                chime, self._last_no_face_beep = "notice", t
            return Command("no_face", "blue", chime=chime, message="Không thấy mặt tài xế: hệ thống tạm không giám sát")
        if l1_on:
            chime = "l1" if (l1_onset and not muted) else None
            return Command("drowsy", "yellow", chime=chime, message="Bạn đang buồn ngủ, hãy dừng xe nghỉ")
        if yawn_on:
            chime = "yawn" if (yawn_onset and not muted) else None
            return Command("yawn", "yellow", chime=chime,
                           message=f"Bạn đã ngáp {self._yawn_n} lần trong 10 phút, nên nghỉ ngơi")
        if state == State.DEGRADED:
            return Command("degraded", "blue", message="Hệ thống chạy chậm, giám sát kém")
        if state in (State.BOOT, State.SELF_TEST, State.CALIBRATING):
            return Command("calibrating", "blue", message="Nhìn thẳng về phía trước và giữ tỉnh táo")
        return Command("ok", "green")
