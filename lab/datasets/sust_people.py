"""Propose a person id for every SUST-DDD clip, for a human to check (dev machine only).

    python -m lab.datasets.sust_people data/SUST data/processed/sust --sheet runs/sust_people/sheet

Why: SUST-DDD files carry no person id (d_X.mp4 / n_X.mp4), and leave-one-person-out needs one; a wrong grouping
leaks a test driver into training and inflates every result. So this tool only PROPOSES groups and draws a contact
sheet; nothing is written into the session metas until a person has looked at the sheet (--apply).

Signals, per clip:
  - its number: clips of one driver are numbered in one run (fps changes line up with blocks of ~40-60 numbers);
  - the phone: source fps (29.5 / 29.83 / 29.92 / 30.01 / 60 are each one block) and the mean bitrate;
  - the scene: a small colour thumbnail of the frame at 5 s (own car, own phone mount);
  - the face: rigid landmark distance ratios from the extracted session (median over face frames).
Step 1 cuts each label's numbered series (d_*, n_*) into blocks where fps changes or the scene/face jumps.
Step 2 links blocks across d and n into people by the mean scene + face descriptor (agglomerative, average link).
"""
from __future__ import annotations

import argparse
import csv
import json
import re
from pathlib import Path

import cv2
import numpy as np

CLIP = re.compile(r"^(?P<lv>[dn])_(?P<num>\d+)")
THUMB = (24, 42)  # w, h of the scene thumbnail (portrait 720x1280 videos)
# rigid points: eye corners, nose bridge/tip, subnasale, chin, cheeks, forehead
PAIRS = [(33, 263), (133, 362), (234, 454), (168, 2), (6, 1), (10, 152), (1, 152), (33, 1), (263, 1), (61, 291)]
CUT_Z = 3.0  # consecutive-clip jump (in robust z units) that starts a new block


def clip_key(path: Path) -> tuple[str, int]:
    m = CLIP.match(path.stem)
    return m["lv"], int(m["num"])


def thumb(video: Path) -> np.ndarray:
    cap = cv2.VideoCapture(str(video))
    cap.set(cv2.CAP_PROP_POS_MSEC, 5000)
    ok, bgr = cap.read()
    cap.release()
    small = cv2.resize(bgr, THUMB, interpolation=cv2.INTER_AREA).astype(np.float32)
    return ((small - small.mean()) / (small.std() + 1e-6)).ravel()


def face_shape(session_csv: Path, aspect: float) -> np.ndarray:
    """Median of rigid distance ratios (each pair / inter-ocular), y scaled by the frame aspect."""
    pts = sorted({p for pr in PAIRS for p in pr})
    with open(session_csv, newline="", encoding="utf-8") as f:
        rows = csv.reader(f)
        head = {n: i for i, n in enumerate(next(rows))}
        idx = {p: [head[f"lm{p:03d}_{c}"] for c in "xyz"] for p in pts}
        ff = head["face_found"]
        vals = []
        for r in rows:
            if r[ff] != "1":
                continue
            xyz = {p: np.array([float(r[i]) for i in idx[p]]) * [1.0, aspect, 1.0] for p in pts}
            d = [np.linalg.norm(xyz[a] - xyz[b]) for a, b in PAIRS]
            vals.append(np.array(d[1:]) / d[0])
    return np.median(vals, axis=0) if vals else np.full(len(PAIRS) - 1, np.nan)


def describe(src: Path, sessions: Path) -> list[dict]:
    out = []
    for video in sorted(src.rglob("*.mp4"), key=clip_key):
        lv, num = clip_key(video)
        label = "drowsy" if lv == "d" else "notdrowsy"
        meta_path = sessions / f"SUST_{label}" / f"SUST_{video.stem}.meta.json"
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
        out.append({"clip": video.stem, "lv": lv, "num": num, "video": str(video), "fps": meta["source_fps"],
                    "kbps": round(meta["video_bytes"] * 8 / 10 / 1000), "face_found": meta["face_found_ratio"],
                    "thumb": thumb(video), "shape": face_shape(meta_path.with_name(meta_path.name.replace(".meta.json", ".csv")),
                                                              meta["frame"]["aspect_hw"])})
    return out


def _robust_z(x: np.ndarray) -> np.ndarray:
    med = np.nanmedian(x)
    mad = np.nanmedian(np.abs(x - med)) * 1.4826 + 1e-9
    return (x - med) / mad


def blocks(clips: list[dict]) -> list[list[int]]:
    """Cut each label's numbered series into runs of one driver."""
    out = []
    for lv in "dn":
        idx = [i for i, c in enumerate(clips) if c["lv"] == lv]
        th = np.array([clips[i]["thumb"] for i in idx])
        sh = np.array([clips[i]["shape"] for i in idx])
        d_th = np.r_[np.nan, np.linalg.norm(np.diff(th, axis=0), axis=1)]
        d_sh = np.r_[np.nan, np.linalg.norm(np.diff(sh, axis=0), axis=1)]
        z = np.fmax(_robust_z(d_th), _robust_z(d_sh))
        cur = [idx[0]]
        for k in range(1, len(idx)):
            a, b = clips[idx[k - 1]], clips[idx[k]]
            if b["fps"] != a["fps"] or b["num"] != a["num"] + 1 or z[k] > CUT_Z:
                out.append(cur)
                cur = []
            cur.append(idx[k])
        out.append(cur)
    return out


def fps_runs(clips: list[dict]) -> list[list[int]]:
    """Blocks of consecutive numbers with one source fps, per label. Scene/face cuts (blocks()) over-split: light
    changes while driving; fps + numbering gave clean edges, so these are the unit a person checks."""
    out = []
    for lv in "dn":
        idx = [i for i, c in enumerate(clips) if c["lv"] == lv]
        cur = [idx[0]]
        for a, b in zip(idx, idx[1:]):
            if clips[b]["fps"] != clips[a]["fps"] or clips[b]["num"] != clips[a]["num"] + 1:
                out.append(cur)
                cur = []
            cur.append(b)
        out.append(cur)
    return out


def face_crop(video: str, session_csv: Path, at_ms: float = 5000, side: int = 72) -> np.ndarray:
    """Face at ~at_ms, cropped from the landmarks the extractor saved (box + 25% margin), grey if no face."""
    with open(session_csv, newline="", encoding="utf-8") as f:
        rows = csv.reader(f)
        head = {n: i for i, n in enumerate(next(rows))}
        xs, ys = [i for n, i in head.items() if n.endswith("_x") and n.startswith("lm")], \
                 [i for n, i in head.items() if n.endswith("_y") and n.startswith("lm")]
        best = None
        for r in rows:
            if r[head["face_found"]] == "1":
                dt = abs(float(r[head["t_ms"]]) - at_ms)
                if best is None or dt < best[0]:
                    best = (dt, float(r[head["t_ms"]]), [float(r[i]) for i in xs], [float(r[i]) for i in ys])
    if best is None:
        return np.full((side, side, 3), 128, np.uint8)
    cap = cv2.VideoCapture(video)
    cap.set(cv2.CAP_PROP_POS_MSEC, best[1])
    ok, bgr = cap.read()
    cap.release()
    h, w = bgr.shape[:2]
    x0, x1, y0, y1 = min(best[2]) * w, max(best[2]) * w, min(best[3]) * h, max(best[3]) * h
    c, half = ((x0 + x1) / 2, (y0 + y1) / 2), max(x1 - x0, y1 - y0) * 0.625
    a, b = int(max(c[0] - half, 0)), int(max(c[1] - half, 0))
    crop = bgr[b:int(min(c[1] + half, h)), a:int(min(c[0] + half, w))]
    return cv2.resize(crop, (side, side), interpolation=cv2.INTER_AREA)


def sheet(clips: list[dict], runs: list[list[int]], sessions: Path, out: Path, every: int = 6, per_row: int = 18) -> None:
    """One strip per fps run: a face every `every` clips (number written under it), wrapped at per_row."""
    side, lab = 72, 14
    strips = []
    for r_i, run in enumerate(runs):
        pick = run[::every] + ([run[-1]] if (len(run) - 1) % every else [])
        tiles = []
        for i in pick:
            c = clips[i]
            label = "drowsy" if c["lv"] == "d" else "notdrowsy"
            img = face_crop(c["video"], sessions / f"SUST_{label}" / f"SUST_{c['clip']}.csv")
            tile = np.full((side + lab, side, 3), 255, np.uint8)
            tile[:side] = img
            cv2.putText(tile, str(c["num"]), (2, side + 11), cv2.FONT_HERSHEY_SIMPLEX, 0.38, (0, 0, 0), 1)
            tiles.append(tile)
        for k in range(0, len(tiles), per_row):
            row = tiles[k:k + per_row]
            row += [np.full_like(tiles[0], 255)] * (per_row - len(row))
            head = np.full((18, side * per_row, 3), 235, np.uint8)
            c0, c1 = clips[run[0]], clips[run[-1]]
            txt = (f"R{r_i:02d}  {c0['clip']}..{c1['clip']}  n={len(run)}  fps {c0['fps']}" if k == 0 else
                   f"R{r_i:02d} (cont.)")
            cv2.putText(head, txt, (4, 13), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 0, 160), 1)
            strips.append(np.vstack([head, np.hstack(row)]))
    out.mkdir(parents=True, exist_ok=True)
    for part, k in enumerate(range(0, len(strips), 12)):  # ~12 strips per image so it stays readable
        cv2.imwrite(str(out / f"sheet_{part + 1:02d}.jpg"), np.vstack(strips[k:k + 12]), [cv2.IMWRITE_JPEG_QUALITY, 85])


# Proposed grouping, read off per-clip face sheets (2026-11-21): people appear in the same order in d_* and n_*;
# edges checked clip by clip. Inclusive clip-number ranges. Not applied until a person confirms the sheet.
PROPOSED = {
    "SUST01": {"d": [(1, 43)], "n": [(1, 77)]},
    "SUST02": {"d": [(44, 95)], "n": [(78, 145)]},
    "SUST03": {"d": [(96, 149)], "n": [(146, 211)]},
    "SUST04": {"d": [(150, 236)], "n": [(212, 244)]},
    "SUST05": {"d": [(237, 283)], "n": [(245, 317)]},
    "SUST06": {"d": [(284, 353)], "n": [(318, 367)]},   # with and without cap (n clips show both)
    "SUST07": {"d": [(354, 389)], "n": [(368, 391)]},
    "SUST08": {"d": [(390, 443)], "n": [(392, 457)]},
    "SUST09": {"d": [(444, 490)], "n": [(458, 530)]},
    "SUST10": {"d": [(491, 569)], "n": [(531, 667)]},   # two looks (haircut/lighting) kept as one: see doc
    "SUST11": {"d": [(570, 603)], "n": [(668, 753)]},
    "SUST12": {"d": [(604, 620), (622, 625), (628, 687)], "n": [(754, 792)]},
    "SUST13": {"d": [(688, 711)], "n": [(793, 887)]},
    "SUST14": {"d": [(712, 735)], "n": [(888, 982)]},
    "SUST15": {"d": [(736, 784)], "n": [(983, 993)]},
    "SUST16": {"d": [(785, 844)], "n": []},             # no not-drowsy clip found for this driver
    "SUST17": {"d": [(845, 898)], "n": [(994, 999)]},
    "SUST18": {"d": [(899, 964)], "n": [(1000, 1053)]},
    "SUST19": {"d": [(621, 621), (626, 627), (965, 975)], "n": [(1054, 1099)]},  # 621/626/627 sit inside SUST12's run
}


def proposed_person(lv: str, num: int) -> str | None:
    hits = [p for p, r in PROPOSED.items() if any(a <= num <= b for a, b in r[lv])]
    return hits[0] if len(hits) == 1 else None


def check_sheet(clips: list[dict], sessions: Path, out: Path, k: int = 7) -> None:
    """One row per proposed person: k drowsy faces | k not-drowsy faces, evenly spread over their clips."""
    side, lab = 96, 14
    rows = []
    for person in PROPOSED:
        tiles = []
        for lv in "dn":
            own = [c for c in clips if c["lv"] == lv and proposed_person(lv, c["num"]) == person]
            pick = [own[int(round(j))] for j in np.linspace(0, len(own) - 1, k)] if own else []
            for c in pick:
                label = "drowsy" if lv == "d" else "notdrowsy"
                t = np.full((side + lab, side, 3), 255, np.uint8)
                t[:side] = face_crop(c["video"], sessions / f"SUST_{label}" / f"SUST_{c['clip']}.csv", side=side)
                cv2.putText(t, c["clip"], (2, side + 11), cv2.FONT_HERSHEY_SIMPLEX, 0.38, (0, 0, 0), 1)
                tiles.append(t)
            tiles += [np.full((side + lab, side, 3), 255, np.uint8)] * (k - len(pick))
            if lv == "d":
                tiles.append(np.full((side + lab, 12, 3), 200, np.uint8))
        nd = sum(1 for c in clips if c["lv"] == "d" and proposed_person("d", c["num"]) == person)
        nn = sum(1 for c in clips if c["lv"] == "n" and proposed_person("n", c["num"]) == person)
        head = np.full((side + lab, 120, 3), 255, np.uint8)
        cv2.putText(head, person, (4, 40), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 160), 2)
        cv2.putText(head, f"d {nd}  n {nn}", (4, 66), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 0, 0), 1)
        rows.append(np.hstack([head] + tiles))
    out.mkdir(parents=True, exist_ok=True)
    for part, k0 in enumerate(range(0, len(rows), 10)):
        cv2.imwrite(str(out / f"check_{part + 1}.jpg"), np.vstack(rows[k0:k0 + 10]), [cv2.IMWRITE_JPEG_QUALITY, 88])


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("src", type=Path, help="folder with the SUST mp4 files")
    ap.add_argument("sessions", type=Path, help="lab/datasets/extract_public.py sust output")
    ap.add_argument("--cache", type=Path, default=Path("data/processed/sust/_descriptors.npz"))
    ap.add_argument("--sheet", type=Path, help="write contact sheets of the fps runs here")
    ap.add_argument("--check", type=Path, help="write the per-person check sheet of PROPOSED here")
    ap.add_argument("--apply", action="store_true", help="write PROPOSED person ids into the session metas "
                                                          "(only after a person confirmed the check sheet)")
    args = ap.parse_args()
    if args.cache.exists():
        z = np.load(args.cache, allow_pickle=True)
        clips = list(z["clips"])
    else:
        clips = describe(args.src, args.sessions)
        np.savez(args.cache, clips=np.array(clips, dtype=object))
    bl = fps_runs(clips)
    print(f"{len(clips)} clips -> {len(bl)} fps runs")
    for b in bl:
        c0, c1 = clips[b[0]], clips[b[-1]]
        print(f"  {c0['clip']:>8s} .. {c1['clip']:<8s} n={len(b):3d} fps {c0['fps']:<6} "
              f"kbps {int(np.median([clips[i]['kbps'] for i in b])):5d}")
    if args.sheet:
        sheet(clips, bl, args.sessions, args.sheet)
        print(f"contact sheets in {args.sheet}")
    missing = [c["clip"] for c in clips if proposed_person(c["lv"], c["num"]) is None]
    print(f"PROPOSED: {len(PROPOSED)} people, {len(clips) - len(missing)} clips assigned, unassigned/double: {missing}")
    if args.check:
        check_sheet(clips, args.sessions, args.check)
        print(f"check sheet in {args.check}")
    if args.apply:
        if missing:
            raise SystemExit("not applied: some clips have no single person")
        for c in clips:
            label = "drowsy" if c["lv"] == "d" else "notdrowsy"
            mp = args.sessions / f"SUST_{label}" / f"SUST_{c['clip']}.meta.json"
            meta = json.loads(mp.read_text(encoding="utf-8"))
            meta["subject_id"] = proposed_person(c["lv"], c["num"])
            meta["subject_source"] = "lab/datasets/sust_people.py PROPOSED, checked by eye on face sheets"
            mp.write_text(json.dumps(meta, indent=2), encoding="utf-8")
        print("person ids written into the metas")


if __name__ == "__main__":
    main()
