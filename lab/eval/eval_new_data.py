"""Score trained GRU folds on NTHU-18 and SUST-DDD before any retraining (dev machine only).

    python -m lab.eval.eval_new_data runs/gru_v2/gru_h48 --out runs/gru_v2/new_data.json

Who is tested, per fold model (fold{k}.pt from lab/training/train_gru.py):
  - NTHU-18, the 14 people no fold has seen; plus the fold's own held-out mirror person (frame labels on the crops:
    shows whether crops behave like the mirror's full frames for the same model).
  - SUST-DDD, all 19 people (no fold has seen them).
Decision per frame = the bench's gru_offset rule: episode logit - driver offset > the fold's threshold_offset_logit,
no face = not drowsy, then the water tank (+5 / -2, warning 50, critical 100). Offset = median episode logit over the
driver's calibration frames (NTHU: the (subject, scenario) nonsleepyCombination start; SUST: the setup's calibration
clips, see load_sust; SUST16 has none and gets the median of the other offsets).
Labels are weak (sequence or clip level), so the metrics are rankings and alarm rates, not frame recall:
  NTHU-18 new people: per sequence, share of frames over threshold and whether the tank reached warning/critical;
    AUC of the sequence's mean offset logit, sleepy (sleepyCombination, slowBlinkWithNodding) vs nonsleepy.
  SUST: AUC of the clip's mean offset logit (episode head, and fatigue head mean), drowsy vs not-drowsy clips; share of
    clips whose tank reached warning/critical; tank alerts per hour of not-drowsy clips.
Caveat: each 10 s SUST clip starts from h = 0 and an empty tank, so the tank needs >= 0.8 s (warning) / 1.7 s
(critical) of drowsy frames inside the clip, and the GRU has no history: harder than the runtime, not easier.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch
from sklearn.metrics import roc_auc_score

from wakeguard.config import THRESHOLD_LV1, THRESHOLD_LV2
from lab.training.gru_model import EyeGRU
from lab.training.eye_dataset import load_nthu18, load_sust
from lab.eval.bench_gru import tank
from lab.training.train_gru import calib_offsets, predict


def load_fold(path: Path) -> tuple[EyeGRU, dict]:
    ck = torch.load(path, map_location="cpu", weights_only=False)
    model = EyeGRU(n_hid=ck["hidden"] if isinstance(ck["hidden"], int) else int(ck["hidden"]))
    model.load_state_dict(ck["state_dict"])
    return model.eval(), ck


def sust_offsets(sessions: list[dict], preds: dict) -> dict[str, float]:
    setup_key = lambda s: (s["person"], s["setup"]) if s["calib_kind"] == "setup" else (s["person"], None)
    acc: dict = {}
    for s in sessions:
        if s["is_calib"]:
            m = s["found"]
            for key in {setup_key(s), (s["person"], None)}:
                acc.setdefault(key, []).append(preds[s["session"]][0][m])
    med = {k: float(np.median(np.concatenate(v))) for k, v in acc.items()}
    pop = float(np.median([v for k, v in med.items() if k[1] is None]))
    return {s["session"]: med.get(setup_key(s), pop) for s in sessions}


def alarm(on: np.ndarray) -> tuple[bool, bool, int]:
    lv = tank(on)
    warn = lv >= THRESHOLD_LV1
    return bool(warn.any()), bool((lv >= THRESHOLD_LV2).any()), int(np.sum(warn[1:] & ~warn[:-1]) + warn[0])


def auc(y, s) -> float | None:
    return round(float(roc_auc_score(y, s)), 3) if len(set(y)) == 2 else None


def nthu18_weak_metrics(sessions: list[dict], z: dict, thr: float) -> dict:
    """Weak-label NTHU sequences. z: session -> offset-corrected episode score per frame."""
    rows = []
    for s in sessions:
        if s.get("label_kind") != "weak":
            continue
        ok = s["found"] & ~s["calib"]
        if not ok.any():
            continue
        zz = z[s["session"]]
        on = (zz > thr) & s["found"]
        w, c, n_warn = alarm(on)
        rows.append({"person": s["person"], "behavior": s["behavior"], "weak": s["weak_target"],
                     "mean_z": float(zz[ok].mean()), "share_on": float(on[ok].mean()), "warning": w, "critical": c,
                     "minutes": float(ok.sum() / 12 / 60), "warn_edges": n_warn})
    by_b = {}
    for b in ("sleepyCombination", "slowBlinkWithNodding", "nonsleepyCombination"):
        rb = [r for r in rows if r["behavior"] == b]
        if not rb:
            continue
        mins = sum(r["minutes"] for r in rb)
        by_b[b] = {"sequences": len(rb), "share_frames_on_median": round(float(np.median([r["share_on"] for r in rb])), 3),
                   "reached_warning": round(float(np.mean([r["warning"] for r in rb])), 3),
                   "reached_critical": round(float(np.mean([r["critical"] for r in rb])), 3),
                   "warning_edges_per_h": round(sum(r["warn_edges"] for r in rb) / mins * 60, 1) if mins else None}
    return {"people": len({r["person"] for r in rows}), "sequences": len(rows),
            "sequence_auc_sleepy_vs_nonsleepy": auc([r["weak"] for r in rows], [r["mean_z"] for r in rows]),
            "by_behavior": by_b}


def sust_metrics(sessions: list[dict], z: dict, thr: float, zf: dict | None = None) -> dict:
    """SUST clips (calibration clips skipped). z: offset-corrected episode score; zf: fatigue logits or None."""
    sc_ep, sc_fa, y, per = [], [], [], {}
    lv = {"drowsy": [], "notdrowsy": []}
    awake_s, awake_edges = 0.0, 0
    for s in sessions:
        if s["source"] != "sust" or s["is_calib"]:
            continue
        f = s["found"]
        if not f.any():
            continue
        zz = z[s["session"]]
        sc_ep.append(float(zz[f].mean())), y.append(s["weak_target"])
        if zf is not None:
            sc_fa.append(float(zf[s["session"]][f].mean()))
        per.setdefault(s["person"], ([], []))[int(s["weak_target"])].append(float(zz[f].mean()))
        w, c, n_warn = alarm((zz > thr) & f)
        lv[s["level"]].append((w, c))
        if s["level"] == "notdrowsy":
            awake_s += len(zz) / 12
            awake_edges += n_warn
    if not y:
        return {}
    pp = {k: auc([0] * len(a) + [1] * len(d), a + d) for k, (a, d) in per.items()}
    rate = lambda lst, i: round(float(np.mean([v[i] for v in lst])), 3) if lst else None
    return {
        "clips_scored": len(y), "clip_auc_episode": auc(y, sc_ep),
        "clip_auc_fatigue_mean": auc(y, sc_fa) if sc_fa else None,
        "per_person_auc_episode": pp,
        "people_auc_over_0.5": int(sum(v > 0.5 for v in pp.values() if v is not None)),
        "people_with_both": int(sum(v is not None for v in pp.values())),
        "drowsy_clips_reached_warning": rate(lv["drowsy"], 0), "drowsy_clips_reached_critical": rate(lv["drowsy"], 1),
        "notdrowsy_clips_reached_warning": rate(lv["notdrowsy"], 0),
        "notdrowsy_clips_reached_critical": rate(lv["notdrowsy"], 1),
        "notdrowsy_warning_edges_per_h": round(awake_edges / awake_s * 3600, 1) if awake_s else None}


def eval_fold(model: EyeGRU, ck: dict, nthu: list[dict], sust: list[dict]) -> dict:
    thr = float(ck["threshold_offset_logit"])
    test_p = set(ck["test_people"])
    framed_people = {s["person"] for s in nthu if s["label_kind"] == "frame"}
    nt = [s for s in nthu if s["person"] not in framed_people or s["person"] in test_p]
    p = predict(model, nt + sust)
    off = calib_offsets(nt, p) | sust_offsets(sust, p)
    z = {k: p[k][0] - off[k] for k in off}
    res = {"threshold_offset_logit": thr, "nthu18_new_people": nthu18_weak_metrics(nt, z, thr)}
    held = [s for s in nt if s["label_kind"] == "frame"]
    if held:
        y = np.concatenate([s["target"][s["found"] & ~np.isnan(s["target"])] for s in held])
        sc = np.concatenate([p[s["session"]][0][s["found"] & ~np.isnan(s["target"])] for s in held])
        res["nthu18_heldout_framed"] = {"person": sorted({s["person"] for s in held}), "frame_auc_on_crops": auc(y, sc)}
    res["sust"] = sust_metrics(sust, z, thr, {k: v[1] for k, v in p.items()})
    return res


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("run", type=Path)
    ap.add_argument("--out", type=Path)
    args = ap.parse_args()
    nthu, sust = load_nthu18(), load_sust()
    out = {}
    for path in sorted(args.run.glob("fold*.pt")):
        model, ck = load_fold(path)
        out[path.stem] = eval_fold(model, ck, nthu, sust)
        print(path.stem, json.dumps(out[path.stem], indent=1, default=str), flush=True)
    if args.out:
        args.out.write_text(json.dumps(out, indent=1, default=str), encoding="utf-8")


if __name__ == "__main__":
    main()
