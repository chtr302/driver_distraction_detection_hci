"""Pack per-frame inputs for training off-machine (Kaggle): only the columns the eye models read (dev machine only).

    python -m lab.training.pack_kaggle data/kaggle_pack            # NTHU + UTA + NTHU-18 + SUST, no own sessions
    python -m lab.training.pack_kaggle data/kaggle_pack --with-own # + own sessions (needs the subjects' consent for this)
    python -m lab.training.pack_kaggle data/kaggle_pack --sources nthu18 sust   # only these sources (adds, keeps the rest)

Per session: <source>/<session>.npz (float32, compressed: t_ms, found, blend 8, eye 12x2, tf 16, lid 28x3,
stage, label) + its meta.json, and code/ with the modules that turn them into model inputs.
The full 1513-column CSVs stay on this machine.
"""
from __future__ import annotations

import argparse
import shutil
from pathlib import Path

import numpy as np

from lab.training.eye_dataset import NTHU18_DIR, NTHU_DIR, ROOT, SUST_DIR, VPMT_DIR, _read

UTA_DIR = ROOT / "data/processed/uta"
CODE = ["wakeguard/vision/features.py", "lab/training/eye_dataset.py", "lab/training/eye_eval.py",
        "lab/eval/eval_b0.py", "lab/eval/eval_inputs.py", "lab/eval/analyze_fatigue_windows.py",
        "lab/training/gru_model.py", "lab/training/gru_data.py", "lab/training/train_gru.py", "lab/datasets/uta_aspect.py"]


def pack(csv_path: Path, out: Path) -> int:
    d = _read(csv_path)
    out.mkdir(parents=True, exist_ok=True)
    arrays = {k: (v.astype(np.float32) if v.dtype.kind == "f" else v) for k, v in d.items()}
    arrays["t_ms"] = d["t_ms"]  # keep ms precision
    np.savez_compressed(out / (csv_path.stem + ".npz"), **arrays)
    shutil.copy(csv_path.with_suffix(".meta.json"), out / csv_path.with_suffix(".meta.json").name)
    return len(d["t_ms"])


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("out", type=Path)
    ap.add_argument("--with-own", action="store_true")
    ap.add_argument("--sources", nargs="+", choices=["nthu", "uta", "nthu18", "sust", "own"],
                    default=["nthu", "uta", "nthu18", "sust"])
    args = ap.parse_args()
    known = {"nthu": NTHU_DIR, "uta": UTA_DIR, "nthu18": NTHU18_DIR, "sust": SUST_DIR, "own": VPMT_DIR}
    names = args.sources + (["own"] if args.with_own and "own" not in args.sources else [])
    sources = {n: known[n] for n in names}
    for name, root in sources.items():
        csvs = sorted(root.glob("*/*.csv"))
        rows = sum(pack(c, args.out / name / c.parent.name) for c in csvs)
        print(f"{name}: {len(csvs)} sessions, {rows} frames", flush=True)
    for c in CODE:
        dst = args.out / "code" / c
        dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy(ROOT / c, dst)
    for pkg in ["wakeguard", "wakeguard/vision", "lab", "lab/training", "lab/eval", "lab/datasets"]:  # regular packages: an installed "lab" must not shadow them
        (args.out / "code" / pkg / "__init__.py").write_text("", encoding="utf-8")
    (args.out / "README.md").write_text(
        "WakeGuard eye-model inputs (private). Per-frame MediaPipe-ONNX outputs at 12 fps, gray3, for NTHU-DDD "
        "(Kaggle mirror, nthu/; 18-person training set, nthu18/), UTA-RLDD folds 1-4 (uta/) and SUST-DDD (sust/)"
        + (" and own sessions" if args.with_own else "") +
        ". Loaders and features: code/. Not for redistribution.\n", encoding="utf-8")


if __name__ == "__main__":
    main()
