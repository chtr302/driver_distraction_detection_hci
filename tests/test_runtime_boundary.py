"""The Pi runtime (wakeguard/) must stay light: no training stack, no MediaPipe, no lab code.

Why: the Pi 4 path is ONNX Runtime + numpy only (CLAUDE.md hard constraints). A stray import of torch or pandas
would add seconds of start-up and hundreds of MB, and lab/ code is never deployed.
Each module is imported in a fresh interpreter so one module's imports cannot hide another's.
"""
from __future__ import annotations

import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
FORBIDDEN = ("torch", "pandas", "mediapipe", "sklearn", "lab")
MODULES = sorted(
    ".".join(p.relative_to(ROOT).with_suffix("").parts)
    for p in (ROOT / "wakeguard").rglob("*.py")
    if p.name != "__init__.py"
)


@pytest.mark.parametrize("module", MODULES)
def test_runtime_module_imports_no_forbidden_package(module: str) -> None:
    code = (
        f"import sys, importlib; importlib.import_module({module!r}); "
        f"bad = sorted({{m.split('.')[0] for m in sys.modules}} & set({FORBIDDEN!r})); print(','.join(bad))"
    )
    r = subprocess.run([sys.executable, "-c", code], cwd=ROOT, capture_output=True, text=True, timeout=120)
    assert r.returncode == 0, r.stderr
    assert r.stdout.strip() == "", f"{module} pulls in: {r.stdout.strip()}"
