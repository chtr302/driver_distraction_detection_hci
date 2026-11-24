"""End-to-end regression: the whole engine on frozen face inputs must reproduce the golden outputs.

Fixtures are made from recordings of people, so they live in runs/regression (git-ignored) and the test is skipped
where they are absent. Create them on the dev machine:
    python lab/eval/replay_video.py data/raw/VPMT/S04_*/S04_*.mp4 data/raw/VPMT/S08_*/S08_*.mp4 --save-inputs runs/regression
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
FIXTURES = sorted((ROOT / "runs/regression").glob("*.inputs.npz"))
sys.path.insert(0, str(ROOT))


@pytest.mark.skipif(not FIXTURES, reason="no fixtures in runs/regression (see module docstring)")
@pytest.mark.parametrize("fixture", FIXTURES, ids=[f.name.split(".")[0] for f in FIXTURES])
def test_engine_matches_golden(fixture: Path) -> None:
    from lab.eval.replay_video import compare, golden_of, run_inputs, thaw
    golden = json.loads(fixture.with_name(fixture.name.replace(".inputs.npz", ".golden.json")).read_text())
    rows, _ = run_inputs(thaw(fixture))
    diffs = compare(golden, golden_of(rows))
    assert not diffs, "\n".join(diffs)
