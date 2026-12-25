"""Load own (VPMT) and NTHU sessions as per-frame eye/head features + targets (dev machine only).

    from lab.training.eye_dataset import load_all
    sessions = load_all()          # cached in data/processed/eye_cache/

Each session dict: person, session, source, t_ms, found, raw (N, 13), x (N, 15), label, target, calib.
  target: 1 drowsy, 0 awake, NaN = not scored (transitions, yawn, unlabeled, calibration frames).
  Baseline = median raw features over the calibration frames (awake, start of the recording), as at trip start.
Rules (docs/design/pipeline-gru.md, decided 2026-11-17/19):
  own: eyes_half / eyes_closed / nodding -> 1; normal / talking -> 0; yawn, unlabeled -> NaN.
       First 1.5 s and last 0.75 s of every step are NaN (actions lag the script by 1-3 s).
       Calibration = S1 normal, 30 s after its first 1.5 s.
  NTHU: drowsy -> 1, notdrowsy -> 0; yawning sequences left out; +-0.75 s around label changes NaN.
       Calibration per (subject, scenario) = first 30 s with a face of the nonsleepyCombination sequence;
       those frames are not scored.
"""
from __future__ import annotations

import csv
import json
import os
from pathlib import Path

import numpy as np

from wakeguard.vision.features import BLEND_FEATURES, EAR_POINTS, LID_POINTS, assemble, baseline, raw_features

ROOT = Path(__file__).resolve().parents[2]
# WAKEGUARD_DATA=<dir of lab/training/pack_kaggle output> reads the packed npz (Kaggle) instead of the CSVs on this machine.
PACK = Path(os.environ["WAKEGUARD_DATA"]) if os.environ.get("WAKEGUARD_DATA") else None
if PACK:
    VPMT_DIR, NTHU_DIR, UTA_DIR, EXT = PACK / "own", PACK / "nthu", PACK / "uta", "npz"
    NTHU18_DIR, SUST_DIR = PACK / "nthu18", PACK / "sust"
else:
    VPMT_DIR, NTHU_DIR, UTA_DIR = ROOT / "data/raw/VPMT", ROOT / "data/processed/nthu", ROOT / "data/processed/uta"
    NTHU18_DIR, SUST_DIR = ROOT / "data/processed/nthu18", ROOT / "data/processed/sust"
    EXT = "csv"
CACHE = ROOT / "data/processed/eye_cache"
UTA_TARGET = {"alert": 0.0, "drowsy": 1.0, "low_vigilant": np.nan}  # per video; low_vigilant kept for analysis only
DROWSY, AWAKE = {"eyes_half", "eyes_closed", "nodding", "drowsy"}, {"normal", "talking", "notdrowsy"}
SKIP_START_S, SKIP_END_S, EDGE_S, CALIB_S = 1.5, 0.75, 0.75, 30.0
NTHU_SIZE = (640, 480)  # checked on 30 random frames of the Kaggle mirror


def _read(csv_path: Path) -> dict:
    """Only the columns the features need, cached as npz (the CSVs have 1513 columns). A packed .npz loads as is."""
    if csv_path.suffix == ".npz":
        z = np.load(csv_path, allow_pickle=False)
        return {k: z[k] for k in z.files}
    # v3: + lid xyz, all 52 blendshapes, brightness. Sources added later get their own cache folder: nthu18 reuses
    # the mirror's folder and file names (NTHU001/NTHU001_glasses_...), which would overwrite its cache.
    src = csv_path.parent.parent.name
    folder = csv_path.parent.name if src in ("nthu", "uta", "VPMT") else f"{src}/{csv_path.parent.name}"
    key = CACHE / folder / (csv_path.stem + ".v3.npz")
    if key.exists() and key.stat().st_mtime >= csv_path.stat().st_mtime:
        z = np.load(key, allow_pickle=False)
        return {k: z[k] for k in z.files}
    with open(csv_path, newline="", encoding="utf-8") as f:
        rows = csv.reader(f)
        head = {name: i for i, name in enumerate(next(rows))}
        bi = [head[f"bs_{n}"] for n in BLEND_FEATURES]
        li = [head[f"lm{p:03d}_{a}"] for p in EAR_POINTS for a in ("x", "y")]
        ti = [head[f"tf_r{r}c{c}"] for r in range(4) for c in range(4)]
        di = [head[f"lm{p:03d}_{a}"] for p in LID_POINTS for a in ("x", "y", "z")]
        ai = [i for n, i in head.items() if n.startswith("bs_")]
        t, found, blend, eye, tf, stage, label, lid, bs, light = [], [], [], [], [], [], [], [], [], []
        marker = []
        for r in rows:
            t.append(float(r[head["t_ms"]]))
            ok = r[head["face_found"]] == "1"
            found.append(ok)
            blend.append([float(r[i]) if ok else 0.0 for i in bi])
            eye.append([float(r[i]) if ok else 0.0 for i in li])
            lid.append([float(r[i]) if ok else 0.0 for i in di])
            bs.append([float(r[i]) if ok else 0.0 for i in ai])
            light.append(float(r[head["brightness"]]))
            tf.append([float(r[i]) if ok else (1.0 if k in (0, 5, 10, 15) else 0.0) for k, i in enumerate(ti)])
            stage.append(r[head["stage"]])
            label.append(r[head["label"]])
            marker.append(r[head["marker"]] if "marker" in head else "")
    d = {"t_ms": np.array(t), "found": np.array(found), "blend": np.array(blend),
         "eye": np.array(eye).reshape(-1, len(EAR_POINTS), 2), "tf": np.array(tf),
         "stage": np.array(stage), "label": np.array(label), "lid": np.array(lid).reshape(-1, len(LID_POINTS), 3),
         "bs52": np.array(bs), "brightness": np.array(light), "bs52_names": np.array([n for n in head if n.startswith("bs_")]),
         "marker": np.array(marker)}  # nthu18: head label (head_normal / head_nodding / head_aside)
    key.parent.mkdir(parents=True, exist_ok=True)
    np.savez(key, **d)
    return d


def _runs(keys: np.ndarray) -> list[tuple[int, int]]:
    """[start, end) index ranges of equal consecutive keys."""
    cut = np.flatnonzero(keys[1:] != keys[:-1]) + 1
    edges = np.concatenate([[0], cut, [len(keys)]])
    return list(zip(edges[:-1], edges[1:]))


def _targets(label: np.ndarray) -> np.ndarray:
    return np.array([1.0 if l in DROWSY else 0.0 if l in AWAKE else np.nan for l in label])


def _session(d: dict, size: tuple[int, int], base: np.ndarray, target: np.ndarray, calib: np.ndarray, **info) -> dict:
    raw = raw_features(d["blend"], d["eye"], d["tf"], *size)
    target = target.copy()
    target[calib] = np.nan
    return {**info, "t_ms": d["t_ms"], "found": d["found"], "raw": raw, "label": d["label"], "base": base,
            "lid": d["lid"], "size": size, "blend": d["blend"],
            "x": assemble(raw, d["t_ms"], d["found"], base), "target": target, "calib": calib}


def load_vpmt() -> list[dict]:
    out = []
    for csv_path in sorted(VPMT_DIR.glob(f"*/*.{EXT}")):
        meta = json.loads(csv_path.with_suffix(".meta.json").read_text(encoding="utf-8"))
        cam = meta["camera"]
        d = _read(csv_path)
        t, target = d["t_ms"], _targets(d["label"])
        calib = np.zeros(len(t), bool)
        steps = np.char.add(np.char.add(d["stage"], "|"), d["label"])
        for a, b in _runs(steps):
            t0, t1 = t[a], t[b - 1]
            target[a:b][(t[a:b] < t0 + SKIP_START_S * 1000) | (t[a:b] > t1 - SKIP_END_S * 1000)] = np.nan
            if d["stage"][a] == "S1_baseline" and d["label"][a] == "normal" and not calib.any():
                calib[a:b] = (t[a:b] >= t0 + SKIP_START_S * 1000) & (t[a:b] < t0 + (SKIP_START_S + CALIB_S) * 1000)
        raw = raw_features(d["blend"], d["eye"], d["tf"], cam["width"], cam["height"])
        base = baseline(raw[calib], d["found"][calib])
        out.append(_session(d, (cam["width"], cam["height"]), base, target, calib, person=meta["subject_id"],
                            session=meta["session_id"], source="own"))
    return out


def load_nthu() -> list[dict]:
    out = []
    groups: dict[tuple[str, str], dict[str, Path]] = {}
    for csv_path in sorted(NTHU_DIR.glob(f"*/*.{EXT}")):
        meta = json.loads(csv_path.with_suffix(".meta.json").read_text(encoding="utf-8"))
        if meta["behavior"] != "yawning":
            groups.setdefault((meta["subject_id"], meta["scenario"]), {})[meta["behavior"]] = csv_path
    for (subject, scenario), seqs in sorted(groups.items()):
        if "nonsleepyCombination" not in seqs:
            print(f"skip {subject} {scenario}: no nonsleepyCombination for calibration")
            continue
        cal = _read(seqs["nonsleepyCombination"])
        ok = cal["found"] & (cal["label"] == "notdrowsy")
        idx = np.flatnonzero(ok)
        cal_mask = np.zeros(len(ok), bool)
        if len(idx):
            cal_mask[idx[cal["t_ms"][idx] < cal["t_ms"][idx[0]] + CALIB_S * 1000]] = True
        raw = raw_features(cal["blend"], cal["eye"], cal["tf"], *NTHU_SIZE)
        base = baseline(raw[cal_mask], cal["found"][cal_mask])
        for behavior, csv_path in sorted(seqs.items()):
            d = cal if behavior == "nonsleepyCombination" else _read(csv_path)
            target, t = _targets(d["label"]), d["t_ms"]
            for a, b in _runs(d["label"])[1:]:
                target[(t >= t[a] - EDGE_S * 1000) & (t < t[a] + EDGE_S * 1000)] = np.nan
            calib = cal_mask if behavior == "nonsleepyCombination" else np.zeros(len(t), bool)
            out.append(_session(d, NTHU_SIZE, base, target, calib, person=subject,
                                session=f"{subject}_{scenario}_{behavior}", source="nthu"))
    return out


def load_uta() -> list[dict]:
    """UTA-RLDD: no frame labels (target all NaN); video_target 1 drowsy / 0 alert / NaN low_vigilant.
    Baseline per video = first 30 s with a face: each video was recorded on its own, with the phone placed anew,
    so a head-pose baseline from another video does not apply. Conservative if a video starts drowsy (the
    baseline absorbs part of the state, which hides signal rather than adding it). Frame size from meta "frame"
    (lab/datasets/uta_aspect.py); EAR is wrong without it."""
    out = []
    for path in sorted(UTA_DIR.glob(f"*/*.{EXT}")):
        meta = json.loads(path.with_name(path.stem + ".meta.json").read_text(encoding="utf-8"))
        if "frame" not in meta:
            raise ValueError(f"{path.name}: no frame size in meta, run lab/datasets/uta_aspect.py first")
        d = _read(path)
        t, f = d["t_ms"], d["found"]
        idx = np.flatnonzero(f)
        calib = np.zeros(len(t), bool)
        if len(idx):
            calib[idx[t[idx] < t[idx[0]] + CALIB_S * 1000]] = True
        size = (meta["frame"]["width"], meta["frame"]["height"])
        raw = raw_features(d["blend"], d["eye"], d["tf"], *size)
        ses = _session(d, size, baseline(raw[calib], f[calib]), np.full(len(t), np.nan), calib,
                       person=meta["subject_id"], session=meta["session_id"], source="uta")
        ses.update(level=meta["level"], uta_fold=meta["uta_fold"], video_target=UTA_TARGET[meta["level"]])
        out.append(ses)
    return out


NTHU18_WEAK = {"sleepyCombination": 1.0, "slowBlinkWithNodding": 1.0, "nonsleepyCombination": 0.0}
# drowsy share of frames in the 4 people with frame labels: 0.885 / 0.716 / 0.005 (docs/design/pipeline-gru.md)


def load_nthu18() -> list[dict]:
    """NTHU training set, 18 people (lab/datasets/extract_public.py nthu18). Same rules as load_nthu, plus:
      - frame labels exist only where the Kaggle mirror had them (people 001/002/005/006, daytime scenarios): matched
        by t_ms (same source frame clock and resampling); label_kind "frame", target as in load_nthu.
      - everywhere else label_kind "weak": target all NaN, weak_target per sequence from NTHU18_WEAK (scenario prior,
        never a frame target). Calibration = first 30 s with a face of nonsleepyCombination with head_normal.
      - crops are square and change size frame to frame; EAR only needs the aspect, so size = (1, 1) scaled to the
        meta's median side.
    Replaces load_nthu (same people, same frames for the 4 shared people)."""
    mirror = {}
    if NTHU_DIR.exists():
        for path in sorted(NTHU_DIR.glob(f"*/*.{EXT}")):
            d = _read(path)
            mirror[path.stem] = dict(zip(d["t_ms"].astype(np.int64).tolist(), d["label"].tolist()))
    groups: dict[tuple[str, str], dict[str, Path]] = {}
    metas: dict[Path, dict] = {}
    for path in sorted(NTHU18_DIR.glob(f"*/*.{EXT}")):
        meta = json.loads(path.with_name(path.stem + ".meta.json").read_text(encoding="utf-8"))
        metas[path] = meta
        if meta["behavior"] != "yawning":
            groups.setdefault((meta["subject_id"], meta["scenario"]), {})[meta["behavior"]] = path
    out = []
    for (subject, scenario), seqs in sorted(groups.items()):
        if "nonsleepyCombination" not in seqs:
            print(f"skip {subject} {scenario}: no nonsleepyCombination for calibration")
            continue
        loaded = {}
        for behavior, path in seqs.items():
            d = _read(path)
            ref = mirror.get(path.stem)
            if ref is not None:
                d["label"] = np.array([ref.get(int(t), "unlabeled") for t in d["t_ms"]])
            loaded[behavior] = (d, ref is not None)
        cal, cal_framed = loaded["nonsleepyCombination"]
        ok = cal["found"] & ((cal["label"] == "notdrowsy") if cal_framed else (cal["marker"] == "head_normal"))
        idx = np.flatnonzero(ok)
        cal_mask = np.zeros(len(ok), bool)
        if len(idx):
            cal_mask[idx[cal["t_ms"][idx] < cal["t_ms"][idx[0]] + CALIB_S * 1000]] = True
        side = metas[seqs["nonsleepyCombination"]]["frame"]["side_px_median"]
        size = (side, side)
        raw = raw_features(cal["blend"], cal["eye"], cal["tf"], *size)
        base = baseline(raw[cal_mask], cal["found"][cal_mask])
        for behavior, (d, framed) in sorted(loaded.items()):
            t = d["t_ms"]
            if framed:
                target = _targets(d["label"])
                for a, b in _runs(d["label"])[1:]:
                    target[(t >= t[a] - EDGE_S * 1000) & (t < t[a] + EDGE_S * 1000)] = np.nan
            else:
                target = np.full(len(t), np.nan)
            calib = cal_mask if behavior == "nonsleepyCombination" else np.zeros(len(t), bool)
            ses = _session(d, size, base, target, calib, person=subject,
                           session=f"{subject}_{scenario}_{behavior}", source="nthu")
            ses.update(label_kind="frame" if framed else "weak", weak_target=NTHU18_WEAK[behavior],
                       scenario=scenario, behavior=behavior, head=d["marker"])
            out.append(ses)
    return out


SUST_WEAK = {"drowsy": 1.0, "notdrowsy": 0.0}
SUST_CALIB_CLIPS = 3  # 3 x 10 s = the 30 s used everywhere else
# Phone moved within one fps run: first clip of the second placement, from a step in median yaw per clip
# (SUST10: about -13 deg before, +15 deg after, in both series; 2026-11-21).
SUST_SETUP_SPLIT = {"SUST10": {"d": 528, "n": 555}}


def load_sust() -> list[dict]:
    """SUST-DDD (lab/datasets/extract_public.py sust; person ids from lab/datasets/sust_people.py --apply). 10 s clips, one label
    per clip (3-person vote), so label_kind "clip": target all NaN, weak_target 1 drowsy / 0 notdrowsy.
    Baseline per setup = (person, source fps, SUST_SETUP_SPLIT side): one person's clips come from more than one phone placement, and the
    placement follows the fps (SUST05: yaw +16 deg at 29.95 fps, -28 deg at 29.97, in both drowsy and not-drowsy
    clips). Calibration = the setup's first SUST_CALIB_CLIPS not-drowsy clips (lowest clip numbers); those clips are
    never scored (calib all True). A setup with too few not-drowsy clips to keep some scored after calibration uses
    the person's baseline (calib_kind "person"); a person with no not-drowsy clip (SUST16) uses the median of the
    other people's baselines (calib_kind "population", so test only)."""
    by_person: dict[str, list[tuple[dict, dict]]] = {}
    for path in sorted(SUST_DIR.glob(f"*/*.{EXT}")):
        meta = json.loads(path.with_name(path.stem + ".meta.json").read_text(encoding="utf-8"))
        if meta.get("subject_id", "unknown") == "unknown":
            raise ValueError(f"{path.name}: no person id, run lab/datasets/sust_people.py --apply first")
        by_person.setdefault(meta["subject_id"], []).append((meta, _read(path)))
    num = lambda m: int("".join(ch for ch in m["clip"].split("_", 1)[1] if ch.isdigit()))
    def setup(m):
        cut = SUST_SETUP_SPLIT.get(m["subject_id"], {}).get(m["clip"][0])
        return (round(float(m["source_fps"]), 2), cut is not None and num(m) >= cut)

    def base_of(rows):
        raw = np.concatenate([raw_features(d["blend"], d["eye"], d["tf"], m["frame"]["width"], m["frame"]["height"])
                              for m, d in rows])
        return baseline(raw, np.concatenate([d["found"] for _, d in rows]))

    plan = {}  # person -> (rows, {setup: base}, person base or None, calib clip names)
    for person, rows in sorted(by_person.items()):
        rows.sort(key=lambda r: (r[0]["level"], num(r[0])))
        awake = [r for r in rows if r[0]["level"] == "notdrowsy"]
        calib, bases = set(), {}
        for fps in sorted({setup(m) for m, _ in rows}):
            a = [r for r in awake if setup(r[0]) == fps]
            if len(a) > SUST_CALIB_CLIPS:
                bases[fps] = base_of(a[:SUST_CALIB_CLIPS])
                calib |= {m["clip"] for m, _ in a[:SUST_CALIB_CLIPS]}
        pbase = None
        if awake:
            first = [r for r in awake if r[0]["clip"] in calib] or awake[:SUST_CALIB_CLIPS]
            calib |= {m["clip"] for m, _ in first}
            pbase = base_of(first)
        plan[person] = (rows, bases, pbase, calib)
    pop = np.median(np.stack([v[2] for v in plan.values() if v[2] is not None]), axis=0)
    out = []
    for person, (rows, bases, pbase, calib) in plan.items():
        for meta, d in rows:
            fps = setup(meta)
            base, kind = (bases[fps], "setup") if fps in bases else (pbase, "person") if pbase is not None else (pop, "population")
            n = len(d["t_ms"])
            ses = _session(d, (meta["frame"]["width"], meta["frame"]["height"]), base, np.full(n, np.nan),
                           np.full(n, meta["clip"] in calib), person=person, session=meta["session_id"], source="sust")
            ses.update(label_kind="clip", weak_target=SUST_WEAK[meta["level"]], level=meta["level"], setup=fps,
                       calib_kind=kind, is_calib=meta["clip"] in calib)
            out.append(ses)
    return out


def load_all(uta: bool = False, nthu18: bool = False, sust: bool = False) -> list[dict]:
    """nthu18=True: the 18-person NTHU set (load_nthu18) instead of the 4-person mirror. sust=True: + SUST-DDD."""
    own = load_vpmt() if VPMT_DIR.exists() else []
    return (own + (load_nthu18() if nthu18 else load_nthu()) + (load_uta() if uta else [])
            + (load_sust() if sust else []))


if __name__ == "__main__":
    ss = load_all()
    people = sorted({s["person"] for s in ss})
    print(f"{len(ss)} sessions, {len(people)} people: {people}")
    for s in ss:
        y = s["target"]
        print(f"{s['session']:45s} frames {len(y):5d} drowsy {int(np.nansum(y)):5d} awake {int(np.sum(y == 0)):5d} "
              f"face {s['found'].mean():.2f} base_blink {s['base'][:2].mean():.2f} base_pitch {s['base'][10]:+.1f}")
