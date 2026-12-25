"""Safety lock (dev/protect.py): safety files, models and safety settings must match tests/protected.json.

A failure here means a change touched what keeps the driver safe. Do not "fix" it by running
`python3 dev/protect.py --update` unless the team lead approved that change; the updated manifest shows in the diff.
"""
from __future__ import annotations

import importlib.util
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("protect", ROOT / "dev" / "protect.py")
protect = importlib.util.module_from_spec(spec)
spec.loader.exec_module(protect)


def test_safety_lock_unchanged():
    saved = json.loads((ROOT / "tests" / "protected.json").read_text(encoding="utf-8"))
    diffs = protect.differences(saved, protect.current())
    assert not diffs, "safety lock broken (needs team lead approval):\n  " + "\n  ".join(diffs)
