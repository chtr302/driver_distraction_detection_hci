"""Record the frame aspect (height / width) of every UTA video in its meta.json (dev machine only).

    python -m lab.datasets.uta_aspect data/processed/uta [--videos data/raw/UTA]

Why: EAR is computed in pixels, so it needs the frame aspect. UTA videos mix portrait and landscape (even within
one person: UTA04 alert 848x480, drowsy 480x848), and the extractor did not record the size. Without it, a person's
EAR baseline from the alert video does not transfer to the drowsy one, and the error correlates with the label.

Source per video:
  "video"     - read from the raw video when it is still on disk (fold 1);
  "estimated" - from the 3D landmarks: MediaPipe gives x, y normalized by width/height and z on the x scale, so
                with the right aspect a the rigid ratio (vertical / horizontal face lengths) equals the population
                value RHO. The candidate aspect closest to RHO wins.
Check (2026-11-20): with the true sizes, RHO median 0.979, sd 0.038, range 0.92-1.05 over 50 videos (UTA fold 1,
NTHU, own); the estimator picked the right aspect for 50/50 of them. Candidates are >= 12% apart.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

H_PAIRS = [(33, 263), (133, 362), (234, 454)]  # outer / inner eye corners, cheeks
V_PAIRS = [(168, 2), (6, 1), (10, 152)]        # nasion-subnasale, bridge-tip, forehead-chin
RHO = 0.979
CANDIDATES = [0.5625, 0.5667, 0.6667, 0.75, 1.3333, 1.5, 1.7667, 1.775, 1.7778]
LABEL_FILE = {"alert": "0", "low_vigilant": "5", "drowsy": "10"}
MAX_SIDE = 640


def face_ratio(d: pd.DataFrame, a: float) -> float:
    def length(i: int, j: int) -> np.ndarray:
        return np.sqrt((d[f"lm{i:03d}_x"] - d[f"lm{j:03d}_x"]) ** 2 + (a * (d[f"lm{i:03d}_y"] - d[f"lm{j:03d}_y"])) ** 2
                       + (d[f"lm{i:03d}_z"] - d[f"lm{j:03d}_z"]) ** 2)
    return float(np.median(sum(length(*p) for p in V_PAIRS) / sum(length(*p) for p in H_PAIRS)))


def estimate(csv_path: Path) -> tuple[float, float]:
    """(aspect, margin): margin = log-distance gap between the best and the runner-up candidate."""
    pts = sorted({p for pr in H_PAIRS + V_PAIRS for p in pr})
    d = pd.read_csv(csv_path, usecols=["face_found"] + [f"lm{p:03d}_{c}" for p in pts for c in "xyz"])
    d = d[d.face_found == 1].iloc[::10]
    score = sorted((abs(np.log(face_ratio(d, a) / RHO)), a) for a in CANDIDATES)
    runner = next(s for s, a in score[1:] if abs(a - score[0][1]) / score[0][1] > 0.02)
    return score[0][1], runner - score[0][0]


def video_aspect(videos: Path, meta: dict) -> float | None:
    import cv2
    person = meta["subject_id"].removeprefix("UTA")
    for p in videos.rglob(f"{person}/*"):
        if p.name.split(".")[0] == LABEL_FILE[meta["level"]] and p.suffix.lower() in (".mov", ".mp4", ".m4v"):
            cap = cv2.VideoCapture(str(p))
            return cap.get(4) / cap.get(3)
    return None


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("root", type=Path)
    ap.add_argument("--videos", type=Path)
    args = ap.parse_args()
    for mp in sorted(args.root.glob("*/*.meta.json")):
        meta = json.loads(mp.read_text(encoding="utf-8"))
        a = video_aspect(args.videos, meta) if args.videos else None
        src, margin = "video", None
        if a is None:
            (a, margin), src = estimate(mp.with_name(mp.name.replace(".meta.json", ".csv"))), "estimated"
        w, h = (MAX_SIDE, round(MAX_SIDE * a)) if a <= 1 else (round(MAX_SIDE / a), MAX_SIDE)
        meta["frame"] = {"width": w, "height": h, "aspect_hw": round(a, 4), "source": src,
                         **({"margin": round(margin, 3)} if margin is not None else {})}
        mp.write_text(json.dumps(meta, indent=2, ensure_ascii=False), encoding="utf-8")
        print(meta["session_id"], meta["frame"], flush=True)


if __name__ == "__main__":
    main()
