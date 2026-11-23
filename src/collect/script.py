"""Collection script v3 as data, plus a runner that maps session time to stage/label.

Spec: docs/design/data-collection.md, section 7.1. Durations are a proposal, tuned after the pilot.
"""
from __future__ import annotations

from dataclasses import dataclass

SCRIPT_ID = "v3"


@dataclass(frozen=True)
class Step:
    label: str
    seconds: float
    instruction: str      # shown to the operator and spoken by the cue pattern
    note: str = ""        # short variant tag for the guide, e.g. "che miệng"


@dataclass(frozen=True)
class Stage:
    id: str
    title: str
    steps: tuple[Step, ...]
    operator_only: bool = False

    @property
    def seconds(self) -> float:
        return sum(s.seconds for s in self.steps)


def _repeat(n: int, *steps: Step) -> tuple[Step, ...]:
    return tuple(steps) * n


_DROWSY = (Step("normal", 5, "Tỉnh táo, nhìn thẳng"), Step("eyes_half", 10, "Mí mắt sụp, lim dim, nhìn vô định"))
# 2.5 s = ~1 s to react + ~1.5 s closed, the length of a nodding-off closure
_CLOSE_EYES = (*_DROWSY, Step("eyes_closed", 2.5, "Nhắm hẳn mắt, đầu thẳng"))
_NOD = (*_DROWSY, Step("nodding", 4, "Mắt nhắm dần, đầu gục từ từ xuống"), Step("normal", 5, "Giật mình ngẩng lên, tỉnh táo"))

# Head turns are not collected: the head-pose rule handles them at runtime
SCRIPT_V3: tuple[Stage, ...] = (
    Stage("S1_baseline", "Lái bình thường", (
        Step("normal", 30, "Nhìn thẳng phía trước, chớp mắt tự nhiên"),
    )),
    # questions, not a text to read: reading pulls the gaze down to the screen, which is not how a driver talks
    Stage("S2_talking", "Nói chuyện", (
        Step("talking", 10, "Nhìn thẳng, trả lời thành tiếng: Hôm nay bạn đã ăn gì?", note="Hôm nay bạn đã ăn gì?"),
        Step("talking", 10, "Nhìn thẳng, trả lời thành tiếng: Đường từ nhà tới chỗ làm thế nào?", note="Đường từ nhà tới chỗ làm thế nào?"),
        Step("talking", 10, "Nhìn thẳng, kể một chuyện vui và cười thoải mái", note="Kể một chuyện vui"),
    )),
    Stage("S3_drift", "Buồn ngủ dần", _repeat(2, *_CLOSE_EYES, *_NOD)),  # 4 rounds: 2 eyes closed, 2 head drop
    Stage("S4_yawn", "Ngáp", _repeat(
        3,
        Step("yawn", 3, "Ngáp thật to"),
        Step("normal", 5, "Bình thường"),
        Step("yawn", 5, "Ngáp, lấy tay che miệng", note="che miệng"),
        Step("normal", 5, "Bình thường, bỏ tay xuống"),
    )),
)


LABEL_GUIDE = {
    "normal": ("Bình thường", "Nhìn thẳng như đang lái, chớp mắt tự nhiên."),
    "talking": ("Nói chuyện", "Nhìn thẳng, trả lời câu hỏi thành tiếng, cười tự nhiên. Vẫn tỉnh táo, mắt mở."),
    "eyes_half": ("Lim dim", "Mí mắt sụp khoảng một nửa, ánh mắt vô định. Không nhắm hẳn."),
    "eyes_closed": ("Nhắm mắt", "Nhắm hẳn hai mắt, đầu giữ thẳng."),
    "yawn": ("Ngáp", "Há miệng thật to như ngáp thật. Một số lần lấy tay che miệng."),
    "nodding": ("Gục đầu", "Mắt nhắm dần, đầu gục từ từ về phía trước, rồi giật mình ngẩng lên."),
}


def summarize(stage: Stage) -> tuple[int, tuple[Step, ...]]:
    """(repeat count, one cycle of steps): S4 becomes 4 x (normal, eyes_half, eyes_closed, normal)."""
    steps = stage.steps
    for period in range(1, len(steps) + 1):
        if len(steps) % period == 0 and steps == steps[:period] * (len(steps) // period):
            return len(steps) // period, steps[:period]
    return 1, steps


def guide(scale: float = 1.0) -> dict:
    stages = []
    for st in ScriptRunner("operator", scale=scale).stages:
        repeat, cycle = summarize(st)
        stages.append({"id": st.id, "title": st.title, "seconds": round(st.seconds), "operator_only": st.operator_only,
                       "repeat": repeat,
                       "steps": [{"label": s.label, "seconds": round(s.seconds, 1), "instruction": s.instruction, "note": s.note}
                                 for s in cycle]})
    return {"script_id": SCRIPT_ID, "scale": scale,
            "labels": [{"id": k, "name": v[0], "how": v[1]} for k, v in LABEL_GUIDE.items()],
            "stages": stages}


@dataclass
class Position:
    stage_index: int
    step_index: int
    stage: Stage
    step: Step
    step_remaining_s: float
    stage_elapsed_s: float


class ScriptRunner:
    """Pure function of stage-relative time; the session owns pauses and rests between stages."""

    def __init__(self, mode: str, scale: float = 1.0, script: tuple[Stage, ...] = SCRIPT_V3):
        stages = [s for s in script if mode == "operator" or not s.operator_only]
        if scale != 1.0:  # dry runs only; recorded in meta.json
            stages = [Stage(s.id, s.title, tuple(Step(p.label, p.seconds * scale, p.instruction, p.note) for p in s.steps),
                            s.operator_only) for s in stages]
        self.stages = tuple(stages)
        self.scale = scale

    def position(self, stage_index: int, stage_elapsed_s: float) -> Position | None:
        """Step at `stage_elapsed_s` into stage `stage_index`, or None once the stage is over."""
        stage = self.stages[stage_index]
        t = 0.0
        for i, step in enumerate(stage.steps):
            if stage_elapsed_s < t + step.seconds:
                return Position(stage_index, i, stage, step, t + step.seconds - stage_elapsed_s, stage_elapsed_s)
            t += step.seconds
        return None

    def total_seconds(self) -> float:
        return sum(s.seconds for s in self.stages)
