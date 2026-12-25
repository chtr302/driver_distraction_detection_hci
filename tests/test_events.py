"""Event log writes changes only and sums time per state/command."""
from __future__ import annotations

import json

from wakeguard.events.log import EventLog
from wakeguard.monitor import FrameOut
from wakeguard.rules.arbiter import Command


def fo(t, state, kind, onsets=()):
    return FrameOut(t=t, state=state, face=True, onsets=list(onsets), command=Command(kind, "green"))


def test_log_records_changes_and_summary(tmp_path):
    log = EventLog(tmp_path / "trip.jsonl", source="test")
    for i in range(24):
        t = i / 12
        log.frame(fo(t, "MONITORING", "ok" if i < 12 else "drowsy", ["L1:A2"] if i == 12 else []), 1.0)
    log.user(2.0, "feedback", value="useful")
    s = log.close()
    recs = [json.loads(line) for line in (tmp_path / "trip.jsonl").read_text().splitlines()]
    types = [r["type"] for r in recs]
    assert types == ["trip_start", "state", "command", "event", "command", "user", "trip_end"]  # cause before effect
    assert s["events"] == {"L1:A2": 1} and s["user"] == {"feedback": 1}
    assert abs(s["command_s"]["ok"] - 1.0) < 0.05 and abs(s["command_s"]["drowsy"] - 11 / 12) < 0.05  # summary rounds to 0.1 s
    assert "image" not in json.dumps(recs) and "landmark" not in json.dumps(recs)
