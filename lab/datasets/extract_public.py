"""Turn a public drowsiness dataset into session CSVs with the collector's 1513-column schema (dev machine only).

    python -m lab.datasets.extract_public nthu data/raw/NTHU data/processed/nthu
    python -m lab.datasets.extract_public nthu data/raw/NTHU data/processed/nthu --limit 2   # quick try on 2 sequences
    python -m lab.datasets.extract_public nthu18 data/NTHU data/processed/nthu18 --shard 0/4 # 18-person training set, resumable
    python -m lab.datasets.extract_public uta data/raw/UTA data/processed/uta                # resumable, one video per session
    python -m lab.datasets.extract_public sust data/SUST data/processed/sust --shard 0/4     # one 10 s clip per session
    python -m lab.datasets.extract_public uta data/raw/UTA data/processed/uta --shard 0/3    # + 1/3, 2/3 in parallel: decoding is the bottleneck

Frames go through the same path as on the Pi: resampled to the Pi's frame rate, `gray3`, then
wakeguard/vision/face_onnx.py with its tracking. So a model trained on these rows sees what the product sees.
The dataset's own label goes to `label` as is (e.g. drowsy / notdrowsy), its behaviour name to `stage`,
and `label_src` names the dataset. A gap in the frame numbers starts a new sequence (tracker reset).
"""
from __future__ import annotations

import argparse
import json
import re
import time
from collections import defaultdict
from pathlib import Path

import cv2

from lab.collect.schema import SPEC_VERSION, RowBuilder, header_line
from wakeguard.vision.capture import apply_color_mode, brightness
from wakeguard.vision.face_onnx import FaceOnnx

TARGET_FPS = 12.0  # what the collector reaches on the Pi 4 (12.1-12.7 fps in the VPMT sessions)
COLOR_MODE = "gray3"
NTHU_NAME = re.compile(r"^(?P<subject>\d+)_(?P<scenario>.+)_(?P<behavior>[A-Za-z]+)_(?P<frame>\d+)_(?P<label>drowsy|notdrowsy)$")


def nthu_sequences(root: Path) -> dict[tuple, list[tuple[int, str, Path]]]:
    """(subject, scenario, behavior) -> [(frame, label, path)] sorted by frame. Night videos are 15 fps, others 30."""
    seqs = defaultdict(list)
    skipped = 0
    for path in root.rglob("*.jpg"):
        m = NTHU_NAME.match(path.stem)
        if not m:
            skipped += 1
            continue
        seqs[(m["subject"], m["scenario"], m["behavior"])].append((int(m["frame"]), m["label"], path))
    for frames in seqs.values():
        frames.sort()
    if skipped:
        print(f"skipped {skipped} files with an unexpected name")
    return dict(seqs)


def split_runs(frames: list[tuple[int, str, Path]]) -> list[list[tuple[int, str, Path]]]:
    runs, cur = [], []
    for item in frames:
        if cur and item[0] != cur[-1][0] + 1:
            runs.append(cur)
            cur = []
        cur.append(item)
    return runs + ([cur] if cur else [])


def resample(run: list[tuple[int, str, Path]], src_fps: float) -> list[tuple[int, str, Path]]:
    """Keep the first frame of each 1/TARGET_FPS slot, so the spacing matches the Pi."""
    keep, last_slot = [], None
    for item in run:
        slot = int(item[0] / src_fps * TARGET_FPS)
        if slot != last_slot:
            keep.append(item)
            last_slot = slot
    return keep


def write_nthu(key: tuple, runs: list, src_fps: float, out_dir: Path, face: FaceOnnx) -> dict:
    subject, scenario, behavior = key
    session_id = f"NTHU{subject}_{scenario}_{behavior}"
    folder = out_dir / f"NTHU{subject}"
    folder.mkdir(parents=True, exist_ok=True)
    rows, found, t_proc = RowBuilder(), 0, 0.0
    with open(folder / f"{session_id}.csv", "w", encoding="utf-8", newline="") as f:
        f.write(header_line())
        for run in runs:
            face.reset()
            for frame, label, path in resample(run, src_fps):
                bgr = cv2.imread(str(path))
                rgb = apply_color_mode(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB), COLOR_MODE)
                a = time.perf_counter()
                result = face.detect(rgb)
                proc_ms = (time.perf_counter() - a) * 1000
                t_proc += proc_ms
                found += result.found
                t_ms = round(frame / src_fps * 1000)  # source frame clock: gaps between runs stay visible in t_ms
                f.write(rows.build(t_ms, result, behavior, label, "nthu", "", proc_ms, brightness(rgb)))
    meta = {"spec_version": SPEC_VERSION, "source": "NTHU-DDD (Kaggle mirror suyashpokle2/nthu-ddd)",
            "session_id": session_id, "subject_id": f"NTHU{subject}", "scenario": scenario, "behavior": behavior,
            "source_fps": src_fps, "target_fps": TARGET_FPS, "color_mode": COLOR_MODE, "runs": len(runs),
            "frames_source": sum(len(r) for r in runs), "frames": rows.frame_idx,
            "face_found_ratio": round(found / max(rows.frame_idx, 1), 3), "face_pipeline": face.info()}
    (folder / f"{session_id}.meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    return {"session": session_id, "frames": rows.frame_idx, "face": meta["face_found_ratio"],
            "ms": round(t_proc / max(rows.frame_idx, 1), 1)}


NTHU18_NAME = re.compile(r"^(?P<subject>\d+)_(?P<scenario>.+)_(?P<behavior>[A-Za-z]+)_(?P<frame>\d{6})_(?P<head>[012])$")
HEAD = {"0": "head_normal", "1": "head_nodding", "2": "head_aside"}


def nthu18_sequences(root: Path) -> dict[tuple, list[tuple[int, str, Path]]]:
    """NTHU training set, 18 people (data/NTHU/<subject>/<scenario>/<behavior>/*.png, square face crops).
    The filename suffix is the HEAD label (0 normal, 1 nodding, 2 looking aside; checked against the mirror's
    drowsy labels on the 4 shared people), not drowsiness. -> (subject, scenario, behavior) -> [(frame, head, path)]."""
    seqs = defaultdict(list)
    skipped = 0
    for path in root.rglob("*.png"):
        m = NTHU18_NAME.match(path.stem)
        if not m:
            skipped += 1
            continue
        seqs[(m["subject"], m["scenario"], m["behavior"])].append((int(m["frame"]), HEAD[m["head"]], path))
    for frames in seqs.values():
        frames.sort()
    if skipped:
        print(f"skipped {skipped} files with an unexpected name")
    return dict(seqs)


def write_nthu18(key: tuple, runs: list, src_fps: float, out_dir: Path, face: FaceOnnx) -> dict:
    """label = "unlabeled" (no drowsiness label in this copy), marker = head label. Crops differ in size frame to
    frame (a face detector's box); each frame goes to the face model at its own size, sizes recorded in the meta."""
    subject, scenario, behavior = key
    session_id = f"NTHU{subject}_{scenario}_{behavior}"
    folder = out_dir / f"NTHU{subject}"
    folder.mkdir(parents=True, exist_ok=True)
    rows, found, t_proc, sizes = RowBuilder(), 0, 0.0, []
    with open(folder / f"{session_id}.csv", "w", encoding="utf-8", newline="") as f:
        f.write(header_line())
        for run in runs:
            face.reset()
            for frame, head, path in resample(run, src_fps):
                bgr = cv2.imread(str(path))
                sizes.append(bgr.shape[1])
                rgb = apply_color_mode(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB), COLOR_MODE)
                a = time.perf_counter()
                result = face.detect(rgb)
                proc_ms = (time.perf_counter() - a) * 1000
                t_proc += proc_ms
                found += result.found
                t_ms = round(frame / src_fps * 1000)  # source frame = round(t_ms * source_fps / 1000)
                f.write(rows.build(t_ms, result, behavior, "unlabeled", "nthu18", head, proc_ms, brightness(rgb)))
    meta = {"spec_version": SPEC_VERSION, "source": "NTHU-DDD training set, 18 people (face crops, head labels only)",
            "session_id": session_id, "subject_id": f"NTHU{subject}", "scenario": scenario, "behavior": behavior,
            "source_fps": src_fps, "target_fps": TARGET_FPS, "color_mode": COLOR_MODE, "runs": len(runs),
            "frames_source": sum(len(r) for r in runs), "frames": rows.frame_idx,
            "frame": {"crop": "square face crop", "side_px_min": min(sizes), "side_px_median": sorted(sizes)[len(sizes) // 2],
                      "side_px_max": max(sizes), "aspect_hw": 1.0, "source": "file"},
            "face_found_ratio": round(found / max(rows.frame_idx, 1), 3), "face_pipeline": face.info()}
    (folder / f"{session_id}.meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    return {"session": session_id, "frames": rows.frame_idx, "face": meta["face_found_ratio"],
            "ms": round(t_proc / max(rows.frame_idx, 1), 1)}


UTA_LABELS = {"0": "alert", "5": "low_vigilant", "10": "drowsy"}  # self-reported, one label per ~10 min video
MAX_SIDE = 640  # phone videos up to 2560 px; the Pi camera gives 640x480


def write_uta(video: Path, out_dir: Path, face: FaceOnnx) -> dict:
    """One UTA-RLDD video -> one session. Resampled on the video's own clock (some phones vary the frame rate)."""
    subject, level = video.parent.name, video.name.split(".")[0]
    session_id = f"UTA{subject}_{UTA_LABELS[level]}"
    folder = out_dir / f"UTA{subject}"
    folder.mkdir(parents=True, exist_ok=True)
    cap = cv2.VideoCapture(str(video))
    src_fps = cap.get(cv2.CAP_PROP_FPS)
    rows, found, t_proc, last_slot = RowBuilder(), 0, 0.0, None
    face.reset()
    with open(folder / f"{session_id}.csv", "w", encoding="utf-8", newline="") as f:
        f.write(header_line())
        while True:
            ok, bgr = cap.read()
            if not ok:
                break
            t_ms = round(cap.get(cv2.CAP_PROP_POS_MSEC))
            slot = int(t_ms / 1000 * TARGET_FPS)
            if slot == last_slot:
                continue
            last_slot = slot
            scale = MAX_SIDE / max(bgr.shape[:2])
            if scale < 1:
                bgr = cv2.resize(bgr, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
            rgb = apply_color_mode(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB), COLOR_MODE)
            a = time.perf_counter()
            result = face.detect(rgb)
            proc_ms = (time.perf_counter() - a) * 1000
            t_proc += proc_ms
            found += result.found
            f.write(rows.build(t_ms, result, f"uta_{UTA_LABELS[level]}", UTA_LABELS[level], "uta", "", proc_ms, brightness(rgb)))
    cap.release()
    meta = {"spec_version": SPEC_VERSION, "source": "UTA-RLDD (Kaggle mirror rishab260/uta-reallife-drowsiness-dataset)",
            "session_id": session_id, "subject_id": f"UTA{subject}", "uta_fold": video.parts[-4].split("_")[0],
            "level": UTA_LABELS[level], "kss_class": int(level), "video": video.name, "source_fps": round(src_fps, 2),
            "target_fps": TARGET_FPS, "color_mode": COLOR_MODE, "max_side": MAX_SIDE, "frames": rows.frame_idx,
            "face_found_ratio": round(found / max(rows.frame_idx, 1), 3), "face_pipeline": face.info()}
    (folder / f"{session_id}.meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    return {"session": session_id, "frames": rows.frame_idx, "face": meta["face_found_ratio"],
            "ms": round(t_proc / max(rows.frame_idx, 1), 1)}


SUST_LABELS = {"d": "drowsy", "n": "notdrowsy"}  # one label per 10 s clip, 3-person vote


def write_sust(video: Path, out_dir: Path, face: FaceOnnx) -> dict:
    """One SUST-DDD clip (10 s, phone video in a real car) -> one session. No person id in the files: subject_id is
    left "unknown" until clips are grouped by person (meta keeps file size, fps and frame size to help that)."""
    clip = video.stem  # d_12 / n_340
    label = SUST_LABELS[clip.split("_")[0]]
    session_id = f"SUST_{clip}"
    folder = out_dir / f"SUST_{label}"
    folder.mkdir(parents=True, exist_ok=True)
    cap = cv2.VideoCapture(str(video))
    src_fps = cap.get(cv2.CAP_PROP_FPS)
    width, height = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    rows, found, t_proc, last_slot, shape = RowBuilder(), 0, 0.0, None, None
    face.reset()
    with open(folder / f"{session_id}.csv", "w", encoding="utf-8", newline="") as f:
        f.write(header_line())
        while True:
            ok, bgr = cap.read()
            if not ok:
                break
            t_ms = round(cap.get(cv2.CAP_PROP_POS_MSEC))
            slot = int(t_ms / 1000 * TARGET_FPS)
            if slot == last_slot:
                continue
            last_slot = slot
            scale = MAX_SIDE / max(bgr.shape[:2])
            if scale < 1:
                bgr = cv2.resize(bgr, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
            shape = bgr.shape[:2]
            rgb = apply_color_mode(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB), COLOR_MODE)
            a = time.perf_counter()
            result = face.detect(rgb)
            proc_ms = (time.perf_counter() - a) * 1000
            t_proc += proc_ms
            found += result.found
            f.write(rows.build(t_ms, result, f"sust_{label}", label, "sust", "", proc_ms, brightness(rgb)))
    cap.release()
    meta = {"spec_version": SPEC_VERSION, "source": "SUST-DDD (Kaggle esrakavalci/sust-ddd)",
            "session_id": session_id, "subject_id": "unknown", "clip": clip, "level": label,
            "video": video.name, "video_bytes": video.stat().st_size, "source_fps": round(src_fps, 2),
            "target_fps": TARGET_FPS, "color_mode": COLOR_MODE, "max_side": MAX_SIDE,
            "frame": {"width": shape[1] if shape else width, "height": shape[0] if shape else height,
                      "source_width": width, "source_height": height,
                      "aspect_hw": round(height / width, 4) if width else None, "source": "video"},
            "frames": rows.frame_idx, "face_found_ratio": round(found / max(rows.frame_idx, 1), 3),
            "face_pipeline": face.info()}
    (folder / f"{session_id}.meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    return {"session": session_id, "frames": rows.frame_idx, "face": meta["face_found_ratio"],
            "ms": round(t_proc / max(rows.frame_idx, 1), 1)}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("dataset", choices=["nthu", "nthu18", "uta", "sust"])
    ap.add_argument("src", type=Path)
    ap.add_argument("out", type=Path)
    ap.add_argument("--limit", type=int, default=0, help="process only the first N sequences")
    ap.add_argument("--shard", default="0/1", help="k/n: this process takes every n-th video from k (run n in parallel)")
    args = ap.parse_args()

    if args.dataset == "uta":
        videos = sorted(p for p in args.src.rglob("*") if p.suffix.lower() in (".mov", ".mp4", ".m4v") and p.name.split(".")[0] in UTA_LABELS)
        print(f"{len(videos)} videos")
        face = FaceOnnx()
        k, n = map(int, args.shard.split("/"))
        for i, video in enumerate(videos[:args.limit or None]):
            if i % n != k:
                continue
            if (args.out / f"UTA{video.parent.name}" / f"UTA{video.parent.name}_{UTA_LABELS[video.name.split('.')[0]]}.meta.json").exists():
                continue  # resumable: a finished session has its meta.json
            print(f"[{i + 1}/{len(videos)}] {write_uta(video, args.out, face)}", flush=True)
        return

    if args.dataset == "sust":
        videos = sorted(p for p in args.src.rglob("*.mp4") if p.stem.split("_")[0] in SUST_LABELS)
        print(f"{len(videos)} clips")
        face = FaceOnnx()
        k, n = map(int, args.shard.split("/"))
        for i, video in enumerate(videos[:args.limit or None]):
            if i % n != k:
                continue
            label = SUST_LABELS[video.stem.split("_")[0]]
            if (args.out / f"SUST_{label}" / f"SUST_{video.stem}.meta.json").exists():
                continue  # resumable
            print(f"[{i + 1}/{len(videos)}] {write_sust(video, args.out, face)}", flush=True)
        return

    if args.dataset == "nthu18":
        seqs = nthu18_sequences(args.src)
        keys = sorted(seqs)
        print(f"{len(seqs)} sequences, {sum(len(v) for v in seqs.values())} frames")
        face = FaceOnnx()
        k, n = map(int, args.shard.split("/"))
        for i, key in enumerate(keys[:args.limit or None]):
            if i % n != k:
                continue
            if (args.out / f"NTHU{key[0]}" / f"NTHU{key[0]}_{key[1]}_{key[2]}.meta.json").exists():
                continue  # resumable
            src_fps = 15.0 if "night" in key[1].lower() else 30.0
            out = write_nthu18(key, split_runs(seqs[key]), src_fps, args.out, face)
            print(f"[{i + 1}/{len(keys)}] {out}", flush=True)
        return

    seqs = nthu_sequences(args.src)
    print(f"{len(seqs)} sequences, {sum(len(v) for v in seqs.values())} frames")
    face = FaceOnnx()
    for i, key in enumerate(sorted(seqs)):
        if args.limit and i >= args.limit:
            break
        src_fps = 15.0 if "night" in key[1].lower() else 30.0
        out = write_nthu(key, split_runs(seqs[key]), src_fps, args.out, face)
        print(f"[{i + 1}/{len(seqs)}] {out}", flush=True)


if __name__ == "__main__":
    main()
