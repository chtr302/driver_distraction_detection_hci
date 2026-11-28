"""End-to-end regression: the whole engine on frozen face inputs must reproduce the golden outputs.

Fixtures are made from recordings of people, so they live in runs/regression (git-ignored), never in the repo.
Where they are looked for: $WAKEGUARD_GOLDEN_DIR, else <repo>/runs/regression.
With REQUIRE_GOLDEN=1 (set by the pre-commit hook, dev/hooks/pre-commit) missing fixtures FAIL instead of skipping,
so a worktree without them cannot pass silently.
Create them on the dev machine:
    python lab/eval/replay_video.py data/raw/VPMT/S04_*/S04_*.mp4 data/raw/VPMT/S08_*/S08_*.mp4 --save-inputs runs/regression
"""
from __future__ import annotations

import json
import os
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
GOLDEN_DIR = Path(os.environ.get("WAKEGUARD_GOLDEN_DIR", ROOT / "runs/regression"))
FIXTURES = sorted(GOLDEN_DIR.glob("*.inputs.npz"))
REQUIRED = os.environ.get("REQUIRE_GOLDEN") == "1"
sys.path.insert(0, str(ROOT))


def test_golden_fixtures_present_when_required():
    if REQUIRED:
        assert FIXTURES, f"REQUIRE_GOLDEN=1 but no fixtures in {GOLDEN_DIR}"
    elif not FIXTURES:
        pytest.skip(f"no fixtures in {GOLDEN_DIR} (set REQUIRE_GOLDEN=1 to make this a failure)")


@pytest.mark.skipif(not FIXTURES, reason="no golden fixtures (see module docstring)")
@pytest.mark.parametrize("fixture", FIXTURES, ids=[f.name.split(".")[0] for f in FIXTURES])
def test_engine_matches_golden(fixture: Path) -> None:
    from lab.eval.replay_video import compare, golden_of, run_inputs, thaw
    golden = json.loads(fixture.with_name(fixture.name.replace(".inputs.npz", ".golden.json")).read_text())
    rows, _ = run_inputs(thaw(fixture))
    diffs = compare(golden, golden_of(rows))
    assert not diffs, "\n".join(diffs)
