"""One output command per frame from all layers, by priority. Why one place: two layers must never drive the LED and
buzzer at once, and the mute rule (L2/L3 cannot be muted) must hold no matter which layer is active.

Priority: L3 sleep > L2 microsleep > fault > distraction > L1 drowsiness > no face > yawn > degraded > calibrating
> ok.
`pattern` is a continuous buzzer rhythm held while the command holds; `chime` is a one-shot sound for this frame.
Pattern names are realised in wakeguard/io (week 2); they must sound different from each other.
"""
from __future__ import annotations

from dataclasses import dataclass, field

from wakeguard import config as C
from wakeguard.state_machine import State

EPS = 1e-6


@dataclass
class Command:
    kind: str                 # ok | calibrating | no_face | degraded | fault | drowsy | yawn | distracted | microsleep
                              # | sleep
    led: str                  # green | blue | yellow | red | white
    pattern: str = "silent"   # continuous: silent | distraction | microsleep | sleep
    chime: str | None = None  # one-shot this frame: l1 | yawn | notice | fault
    message: str = ""
    mutable: bool = True      # False: the mute button has no effect on this command
    events: list[str] = field(default_factory=list)


class Arbiter:
    def __init__(self):
        self._l1_until = float("-inf")
        self._yawn_until = float("-inf")
        self._yawn_n = 0
        self._last_no_face_beep = float("-inf")
        self._fault_beeped = False  # Euro NCAP: the audible "not working" cue once per journey, visual stays

    def acknowledge_l1(self) -> None:
        """The driver's "acknowledge" clears the soft messages (L1 and yawn)."""
        self._l1_until = float("-inf")
        self._yawn_until = float("-inf")

    def step(self, t: float, state: State, *, l2l3_level: int = 0, unresponsive: bool = False,
             distracted: bool = False, l1_onset: bool = False, no_face_onset: bool = False,
             no_face: bool = False, slow: bool = False, muted: bool = False, yawn_onset: int = 0) -> Command:
        """yawn_onset: the yawn count that just raised a yawn alert, 0 when none did."""
        if l1_onset:
            self._l1_until = t + C.L1_DISPLAY_S
        if yawn_onset:
            self._yawn_until, self._yawn_n = t + C.YAWN_DISPLAY_S, yawn_onset
        l1_on = t < self._l1_until - EPS
        yawn_on = t < self._yawn_until - EPS

        if l2l3_level == 3:
            msg = "NGỦ GẬT! DỪNG XE NGAY" + (" (không phản hồi)" if unresponsive else "")
            return Command("sleep", "red", "sleep", message=msg, mutable=False)
        if l2l3_level == 2:
            return Command("microsleep", "red", "microsleep", message="Nhắm mắt quá lâu! Mở mắt ra", mutable=False)
        if state == State.FAULT:  # above L1/distraction: a stale yellow must not hide that the monitor is blind
            chime = None
            if not self._fault_beeped:
                chime, self._fault_beeped = "fault", True
            return Command("fault", "white", chime=chime, message="Lỗi camera: hệ thống KHÔNG giám sát được")
        if distracted:
            return Command("distracted", "yellow", "distraction", message="Nhìn về phía đường", mutable=False)
        if l1_on:
            chime = "l1" if (l1_onset and not muted) else None
            return Command("drowsy", "yellow", chime=chime, message="Bạn đang buồn ngủ, hãy dừng xe nghỉ")
        if yawn_on and not no_face:  # nobody in view: say so, rather than an advice to rest
            chime = "yawn" if (yawn_onset and not muted) else None
            return Command("yawn", "yellow", chime=chime,
                           message=f"Bạn đã ngáp {self._yawn_n} lần trong 10 phút, nên nghỉ ngơi")
        if no_face or state == State.DEGRADED:
            chime = None
            if no_face_onset and t - self._last_no_face_beep >= C.NO_FACE_BEEP_EVERY_S - EPS:
                chime, self._last_no_face_beep = "notice", t
            msg = "Không thấy mặt tài xế: hệ thống tạm không giám sát" if no_face else "Hệ thống chạy chậm, giám sát kém"
            return Command("no_face" if no_face else "degraded", "blue", chime=chime, message=msg)
        if state in (State.BOOT, State.SELF_TEST, State.CALIBRATING):
            return Command("calibrating", "blue", message="Nhìn thẳng về phía trước và giữ tỉnh táo")
        return Command("ok", "green")
