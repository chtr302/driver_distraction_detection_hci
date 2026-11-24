"""Replay recordings through the whole product engine (wakeguard.monitor.Monitor): calibration, GRU, every rule
layer, state machine, arbiter, event log. As fast as the machine allows (not real time; for that use
`python -m wakeguard.app --video FILE`).

    python lab/eval/replay_video.py VIDEO [VIDEO ...] --out runs/replay
    python lab/eval/replay_video.py VIDEO --save-inputs runs/regression     # freeze face inputs + golden outputs
    python lab/eval/replay_video.py --check runs/regression                 # same engine on frozen inputs: diff?

Per video: <stem>.csv (one row per processed frame: t, state, command, face, closed_s, ema, l1_share, distracted,
events), <stem>.jsonl (the event log the product writes) and a summary line.
--save-inputs stores the face model's per-frame outputs (blendshapes, 12 eye points, head matrix: no image) and the
engine's outputs as golden files. --check re-runs the engine on those inputs without the face model and reports any
difference; tests/test_regression.py does the same under pytest. Regenerate the golden files only after a change
that is meant to alter the outputs, and say so in the commit.
Frozen inputs are derived from recordings of people: they stay in runs/ (git-ignored), never in the repo.
"""
from __future__ import annotations

import argparse
import csv
import json
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path.cwd()))
from wakeguard.events.log import EventLog  # noqa: E402
from wakeguard.monitor import Monitor  # noqa: E402

COLS = ["t", "state", "command", "face", "closed_s", "ema", "l1_share", "distracted", "events"]


def run_inputs(frames, log_path: Path | None = None, source: str = "replay"):
    """frames: iterable of (t_s, inputs or None, width, height). Returns (rows, summary)."""
    mon = Monitor()
    mon.start(0.0)
    log = EventLog(log_path, source=source) if log_path is not None else None
    rows = []
    for t, inp, w, h in frames:
        p0 = time.perf_counter()
        o = mon.step(t, inp, w, h)
        ms = (time.perf_counter() - p0) * 1000
        if log is not None:
            log.frame(o, ms)
        rows.append({"t": round(t, 3), "state": o.state, "command": o.command.kind, "face": int(o.face),
                     "closed_s": round(o.closed_s, 3), "ema": "" if o.ema is None else round(o.ema, 4),
                     "l1_share": round(o.l1_share, 4), "distracted": int(o.distracted), "events": "|".join(o.onsets)})
    summary = log.close() if log is not None else None
    return rows, summary


def video_inputs(path: Path, color: str = "gray3"):
    """(t, inputs, w, h) per frame at 12 fps, plus the raw arrays for --save-inputs."""
    from lab.eval.run_video import frames_at
    from wakeguard import config as C
    from wakeguard.vision.capture import apply_color_mode
    from wakeguard.vision.face_onnx import FaceOnnx
    from wakeguard.vision.features import face_inputs
    face = FaceOnnx()
    try:
        for t_ms, rgb in frames_at(path, C.FPS):
            img = apply_color_mode(rgb, color)
            h, w = img.shape[:2]
            yield t_ms / 1000, face_inputs(face.detect(img)), w, h
    finally:
        face.close()


def write_csv(rows, path: Path) -> None:
    with open(path, "w", newline="", encoding="utf-8") as f:
        wr = csv.DictWriter(f, fieldnames=COLS)
        wr.writeheader()
        wr.writerows(rows)


def freeze(frames, path: Path) -> list:
    frames = list(frames)
    n = len(frames)
    t = np.array([f[0] for f in frames])
    found = np.array([f[1] is not None for f in frames])
    blend = np.zeros((n, 8))
    eye = np.zeros((n, 12, 2))
    tf = np.zeros((n, 16))
    for i, (_, inp, _, _) in enumerate(frames):
        if inp is not None:
            blend[i], eye[i], tf[i] = inp
    np.savez_compressed(path, t=t, found=found, blend=blend, eye=eye, tf=tf, size=np.array(frames[0][2:4]))
    return frames


def thaw(path: Path):
    z = np.load(path)
    w, h = (int(v) for v in z["size"])
    for i in range(len(z["t"])):
        inp = (z["blend"][i], z["eye"][i], z["tf"][i]) if z["found"][i] else None
        yield float(z["t"][i]), inp, w, h


def golden_of(rows) -> dict:
    return {"n": len(rows), "events": [(r["t"], r["events"]) for r in rows if r["events"]],
            "commands": [(r["t"], r["command"]) for i, r in enumerate(rows) if i == 0 or r["command"] != rows[i - 1]["command"]],
            "states": [(r["t"], r["state"]) for i, r in enumerate(rows) if i == 0 or r["state"] != rows[i - 1]["state"]],
            "ema": [r["ema"] for r in rows]}


def compare(golden: dict, now: dict, ema_tol: float = 1e-4) -> list[str]:
    diffs = []
    for k in ("n", "events", "commands", "states"):
        g, c = golden[k], now[k]
        if k != "n":
            g, c = [tuple(x) for x in g], [tuple(x) for x in c]
        if g != c:
            diffs.append(f"{k}: golden {str(g)[:200]} vs now {str(c)[:200]}")
    ge = np.array([np.nan if v == "" else v for v in golden["ema"]], float)
    ce = np.array([np.nan if v == "" else v for v in now["ema"]], float)
    if ge.shape != ce.shape or not np.allclose(ge, ce, atol=ema_tol, equal_nan=True):
        d = np.nanmax(np.abs(ge - ce)) if ge.shape == ce.shape else float("nan")
        diffs.append(f"ema: max difference {d:.2e} (tolerance {ema_tol})")
    return diffs


def check(folder: Path) -> int:
    bad = 0
    fixtures = sorted(folder.glob("*.inputs.npz"))
    for fx in fixtures:
        golden = json.loads(fx.with_name(fx.name.replace(".inputs.npz", ".golden.json")).read_text())
        rows, _ = run_inputs(thaw(fx))
        diffs = compare(golden, golden_of(rows))
        print(f"{fx.name}: {'OK' if not diffs else 'DIFF'} ({len(rows)} frames)")
        for d in diffs:
            print("   ", d)
        bad += bool(diffs)
    if not fixtures:
        print(f"no fixtures in {folder}")
    return bad


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("videos", nargs="*", type=Path)
    ap.add_argument("--out", type=Path, default=Path("runs/replay"))
    ap.add_argument("--color", default="gray3")
    ap.add_argument("--save-inputs", type=Path, help="freeze inputs and golden outputs into this folder")
    ap.add_argument("--check", type=Path, help="re-run frozen inputs in this folder and compare to golden")
    a = ap.parse_args()
    if a.check:
        sys.exit(1 if check(a.check) else 0)
    for v in a.videos:
        frames = video_inputs(v, a.color)
        if a.save_inputs:
            a.save_inputs.mkdir(parents=True, exist_ok=True)
            frames = freeze(frames, a.save_inputs / f"{v.stem}.inputs.npz")
        a.out.mkdir(parents=True, exist_ok=True)
        rows, summary = run_inputs(frames, a.out / f"{v.stem}.jsonl")
        write_csv(rows, a.out / f"{v.stem}.csv")
        if a.save_inputs:
            (a.save_inputs / f"{v.stem}.golden.json").write_text(json.dumps(golden_of(rows)))
        print(json.dumps({"video": v.name, **summary}, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
