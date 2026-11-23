"""Bundle the Kaggle pack into one plain tar per source for upload (dev machine only).

    python -m lab.training.bundle_kaggle data/kaggle_pack OUT_DIR
    lab.kaggle datasets version -p OUT_DIR -m "one tar per source"

Why: on 2026-11-21 every kernel that mounted dataset v6 (5,216 small files) sat QUEUED, while the same kernels
without the dataset started within a minute. v5 had about 355 files and ran. One file per source keeps the mount small;
run.py (lab/training/build_kernel.py) unpacks the bundles to local disk before training.
The bundles are uncompressed tars (the npz inside are already compressed) named *.pack, not *.tar, so Kaggle does not
unpack them on upload and bring the file count back.
"""
from __future__ import annotations

import argparse
import shutil
import tarfile
from pathlib import Path

SOURCES = ["nthu", "uta", "nthu18", "sust"]


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("pack", type=Path)
    ap.add_argument("out", type=Path)
    a = ap.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    shutil.copy(a.pack / "dataset-metadata.json", a.out / "dataset-metadata.json")
    if (a.pack / "README.md").exists():
        shutil.copy(a.pack / "README.md", a.out / "README.md")
    for src in SOURCES:
        files = sorted(p for p in (a.pack / src).rglob("*") if p.is_file())
        dst = a.out / f"{src}.pack"
        with tarfile.open(dst, "w") as tar:
            for p in files:
                tar.add(p, arcname=str(p.relative_to(a.pack)))
        print(f"{dst.name}: {len(files)} files, {dst.stat().st_size / 2**20:.0f} MB")


if __name__ == "__main__":
    main()
