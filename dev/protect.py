"""Safety lock: fingerprints of the files and settings that keep the driver safe.

    python3 dev/protect.py            # show what differs from tests/protected.json (exit 1 if anything does)
    python3 dev/protect.py --update   # write the current state into tests/protected.json

Why: coding sessions must not loosen L2/L3, the no-face / fault rules, the arbiter, the models or the safety tests
without a human seeing it. tests/test_protected.py fails on any difference; the only way through is --update, and
that change to tests/protected.json shows up in the diff for the team lead to approve.
"""
from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
MANIFEST = ROOT / "tests" / "protected.json"

FILES = [  # safety logic, models, and the tests that pin them
    "wakeguard/rules/closure.py",
    "wakeguard/rules/microsleep.py",
    "wakeguard/rules/arbiter.py",
    "wakeguard/rules/health.py",
    "wakeguard/state_machine.py",
    "wakeguard/io/patterns.py",
    "wakeguard/model/gru_alarm.py",
    "models/eye_gru_v3/eye_gru_v3_m0.onnx",
    "models/eye_gru_v3/eye_gru_v3_m1.onnx",
    "models/eye_gru_v3/eye_gru_v3_m2.onnx",
    "models/eye_gru_v3/rule.json",
    "models/face_onnx/face_detector.onnx",
    "models/face_onnx/face_landmarks_detector.onnx",
    "models/face_onnx/face_blendshapes.onnx",
    "tests/test_rules.py",
    "tests/test_io.py",
    "tests/test_quality.py",
    "tests/test_runtime_boundary.py",
    "tests/test_regression.py",
    "tests/test_protected.py",
    "tests/test_trips_api.py",     # U1 acceptance tests, written by the reviewer
    "tests/test_calibration.py",   # C1 acceptance tests, written by the reviewer
    "dev/protect.py",
    "dev/hooks/pre-commit",
]
SETTINGS = [  # wakeguard/config.py values (other settings in that file stay free to change)
    "FPS", "CALIB_S", "CALIB_MIN_FACE", "CLOSURE_BLINK_DELTA", "CLOSURE_EAR_RATIO", "POP_BASE_BLINK", "POP_BASE_EAR",
    "L1_BOUNDS", "L2_CLOSED_S", "L2_OPEN_CLEAR_S", "L3_CLOSED_S", "L3_OPEN_CLEAR_S", "L3_UNRESPONSIVE_S",
    "DISTRACTION_ALERTS", "NO_FACE_S", "CAMERA_STALL_S", "MIN_FPS", "HEALTH_FPS_WINDOW_S",
    "QUALITY_WINDOW_S", "QUALITY_MIN_FACE", "QUALITY_BRIGHTNESS", "QUALITY_MIN_FPS",
]


def current() -> dict:
    sys.path.insert(0, str(ROOT))
    import importlib
    import wakeguard.config as cfg
    importlib.reload(cfg)
    files = {}
    for f in FILES:
        p = ROOT / f
        files[f] = hashlib.sha256(p.read_bytes()).hexdigest() if p.exists() else "MISSING"
    settings = {k: json.loads(json.dumps(getattr(cfg, k, "MISSING"))) for k in SETTINGS}
    return {"files": files, "settings": settings}


def differences(saved: dict, now: dict) -> list[str]:
    out = []
    for f in sorted(set(saved["files"]) | set(now["files"])):
        if saved["files"].get(f) != now["files"].get(f):
            out.append(f"file changed: {f}")
    for k in sorted(set(saved["settings"]) | set(now["settings"])):
        if saved["settings"].get(k) != now["settings"].get(k):
            out.append(f"setting changed: {k} {saved['settings'].get(k)!r} -> {now['settings'].get(k)!r}")
    return out


def main() -> None:
    now = current()
    if "--update" in sys.argv:
        MANIFEST.write_text(json.dumps(now, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
        print(f"wrote {MANIFEST.relative_to(ROOT)}: {len(now['files'])} files, {len(now['settings'])} settings")
        return
    diffs = differences(json.loads(MANIFEST.read_text(encoding="utf-8")), now)
    print("\n".join(diffs) if diffs else "protected files and settings unchanged")
    sys.exit(1 if diffs else 0)


if __name__ == "__main__":
    main()
