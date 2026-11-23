"""Train and evaluate GRU v3 with weak labels: NTHU-18 sequences and SUST-DDD clips (training machine / Kaggle).

    python -m lab.training.train_v3 --arm C --seed 0 --out runs/v3/C_s0
    python -m lab.training.train_v3 --arm B0 --out runs/v3/B0           # rule baseline on the same folds
    python -m lab.training.train_v3 --arm C --quick --out runs/v3/quick  # smoke test: 1 fold, 1 inner, few steps
    WAKEGUARD_DATA=/kaggle/input/wakeguard-eye-inputs python -m lab.training.train_v3 ...

Plan: docs/design/pipeline-gru.md, "GRU v3 training plan". What each source teaches:
  NTHU framed (001/002/005/006 daytime): frame labels, as v2.
  NTHU-18 weak sequences: nonsleepyCombination -> every frame awake (0.5% drowsy in the framed people), head_aside
    frames -> awake (0.5%), head_nodding frames -> drowsy (96.8%); nodding inside nonsleepy is left out. The rest
    of sleepy / slowBlink sequences is drowsy 72-88% of frames, not which ones: a bag (10 s crop, label 1).
  SUST clips: bag with the clip's vote label.
  UTA: fatigue head on 60 s crops, as v2.
Bag loss: mean of the top 50% frame logits of the crop vs the bag label (multiple-instance). Why top 50%, not all
frames: 12-28% of a sleepy sequence is awake, and "every frame drowsy" would teach that a plain blink is drowsy.
Arms: A = v2 recipe (framed NTHU + UTA) on the new folds; B = A + NTHU-18 weak; C = B + SUST; D = C without the
fatigue loss (lam 0); B0 = the rule, fitted on the training side.
Folds: 6 outer folds by person. Fold k tests 3 NTHU people (each framed person in its own fold), 3-4 SUST people,
and UTA official fold k+1 for k < 4. SUST16 has no awake clip (population baseline): test only. Inner 3 folds on
the training people (same scheme) pick epochs, temperature and the alarm threshold; nothing is tuned on test people.
Threshold: 5% false-positive rate on pooled inner-validation awake frames, on logits minus the driver offset
(the runtime rule). Awake frames = target 0 (framed + weak awake frames) + not-drowsy SUST clips.
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch
from sklearn.metrics import roc_auc_score
from torch import nn

from wakeguard.config import THRESHOLD_LV1
from lab.training.eye_dataset import EDGE_S, _runs, load_all
from lab.training.eye_eval import TARGET_FPR, person_metrics
from lab.training.gru_data import Bags, Crops, scaler
from lab.training.gru_model import EyeGRU, n_params
from lab.eval.bench_gru import metrics as tank_metrics, tank
from lab.eval.eval_b0 import fit_b0
from lab.eval.eval_new_data import nthu18_weak_metrics, sust_metrics, sust_offsets
from lab.training.train_gru import DEV, calib_offsets, fatigue_eval, fit_temperature, predict

ARMS = ("A", "B", "C", "D", "B0")
TOPK = 0.5


# ---------- labels ----------
def add_v3_labels(sessions: list[dict]) -> None:
    """In place: frame targets for weak NTHU frames we trust, bag targets for the rest (see module doc)."""
    for s in sessions:
        s["bag_target"] = np.nan
        if s["source"] == "nthu" and s.get("label_kind") == "weak":
            head, t = s["head"], s["t_ms"]
            y = np.full(len(t), np.nan)
            if s["behavior"] == "nonsleepyCombination":
                y[:] = 0.0
                y[head == "head_nodding"] = np.nan
            else:
                y[head == "head_nodding"] = 1.0
            y[head == "head_aside"] = 0.0
            for a, _ in _runs(head)[1:]:  # head labels change: same +-0.75 s margin as the frame labels
                y[(t >= t[a] - EDGE_S * 1000) & (t < t[a] + EDGE_S * 1000)] = np.nan
            y[s["calib"]] = np.nan
            s["target"] = y
            s["bag_target"] = s["weak_target"]
            s["bag_mask"] = head != "head_aside"
        elif s["source"] == "sust":
            s["bag_target"] = s["weak_target"]
            s["bag_mask"] = np.ones(len(s["t_ms"]), bool)


def test_only(s: dict) -> bool:
    return s["source"] == "sust" and s["calib_kind"] == "population"


def arm_train_filter(arm: str):
    def keep(s: dict) -> bool:
        if test_only(s) or s["source"] == "own":
            return False
        if s["source"] == "uta":
            return True
        if s["source"] == "nthu":
            return s.get("label_kind", "frame") == "frame" or arm in ("B", "C", "D")
        return s["source"] == "sust" and arm in ("C", "D")
    return keep


# ---------- folds ----------
def folds_v3(sessions: list[dict], k: int) -> list[tuple[set, set]]:
    """Person-disjoint folds, balanced per source: framed NTHU people first (one per fold), then the other NTHU
    people to the emptiest folds, SUST people round robin, UTA by official fold (group g -> fold g % k; for k = 6
    only folds 0-3 get UTA test people)."""
    people = {}
    for s in sessions:
        people.setdefault(s["person"], s)
    framed = sorted({s["person"] for s in sessions if s["source"] == "nthu" and s.get("label_kind", "frame") == "frame"})
    nthu = sorted({p for p, s in people.items() if s["source"] == "nthu"} - set(framed))
    sust = sorted(p for p, s in people.items() if s["source"] == "sust")
    uta_groups = sorted({s["uta_fold"] for s in sessions if s["source"] == "uta"})
    test = [set() for _ in range(k)]
    count = [0] * k
    for p in framed + nthu:
        i = int(np.argmin(count))
        test[i].add(p)
        count[i] += 1
    for j, p in enumerate(sust):
        test[j % k].add(p)
    for g, f in enumerate(uta_groups):
        test[g % k] |= {s["person"] for s in sessions if s["source"] == "uta" and s["uta_fold"] == f}
    everyone = set(people)
    return [(t, everyone - t) for t in test]


# ---------- scores ----------
def offsets(sessions: list[dict], p: dict) -> dict[str, float]:
    """Per-driver offset (median episode logit over calibration frames); NaN groups get the median offset."""
    off = calib_offsets([s for s in sessions if s["source"] != "sust"], p)
    sust = [s for s in sessions if s["source"] == "sust"]
    if sust:
        off |= sust_offsets(sust, p)
    vals = [v for v in off.values() if not np.isnan(v)]
    fill = float(np.median(vals)) if vals else 0.0
    return {k: (fill if np.isnan(v) else v) for k, v in off.items()}


def awake_scores(sessions: list[dict], z: dict) -> np.ndarray:
    out = []
    for s in sessions:
        if s["source"] == "uta":
            continue
        if s["source"] == "sust":
            if s["level"] == "notdrowsy" and not s["is_calib"]:
                out.append(z[s["session"]][s["found"]])
            continue
        out.append(z[s["session"]][s["found"] & (s["target"] == 0)])
    return np.concatenate(out) if out else np.zeros(0)


def val_score(sessions: list[dict], p: dict, use_fatigue: bool) -> dict:
    """Inner-validation numbers for the epoch choice: one AUC per source, then their mean."""
    off = offsets(sessions, p)
    z = {k: p[k][0] - off[k] for k in off}
    out = {}
    framed = [s for s in sessions if s["source"] == "nthu" and s.get("label_kind", "frame") == "frame"]
    if framed:
        y = np.concatenate([s["target"][s["found"] & ~np.isnan(s["target"])] for s in framed])
        sc = np.concatenate([z[s["session"]][s["found"] & ~np.isnan(s["target"])] for s in framed])
        out["nthu_frame_auc"] = float(roc_auc_score(y, sc)) if len(np.unique(y)) == 2 else None
    out["nthu_weak_seq_auc"] = nthu18_weak_metrics(sessions, z, np.inf)["sequence_auc_sleepy_vs_nonsleepy"]
    out["sust_clip_auc"] = sust_metrics(sessions, z, np.inf).get("clip_auc_episode")
    if use_fatigue:
        out["uta_window_auc"] = fatigue_eval(sessions, p).get("window_auc")
    vals = [v for v in out.values() if v is not None]
    out["score"] = float(np.mean(vals)) if vals else float("nan")
    return out


# ---------- training ----------
def topk_mean(z: torch.Tensor, m: torch.Tensor, frac: float = TOPK) -> tuple[torch.Tensor, torch.Tensor]:
    """Mean of the top frac of masked logits per row -> (pooled (B,), row has frames (B,))."""
    n = m.sum(1)
    srt = torch.where(m, z, torch.full_like(z, -1e9)).sort(dim=1, descending=True).values
    k = torch.ceil(frac * n.float()).clamp_min(1)
    take = torch.arange(z.shape[1], device=z.device)[None, :] < k[:, None]
    pooled = torch.where(take, srt, torch.zeros_like(srt)).sum(1) / k
    return pooled, n > 0


def train(train_s: list[dict], epochs: int, args, val_s: list[dict] | None = None, seed: int = 0):
    torch.manual_seed(seed)
    model = EyeGRU(n_hid=args.hidden, dropout=args.dropout).to(DEV)
    model.set_scaler(*scaler(train_s))
    crops = Crops(train_s, seed)
    if crops.ep:  # half of the episode crops from frame-labelled sessions, half from weak awake / nodding frames
        kind = np.array([s.get("label_kind", "frame") == "frame" for s in crops.ep])
        if kind.any() and (~kind).any():
            w = crops.ep_w.copy()
            w[kind] *= 0.5 / w[kind].sum()
            w[~kind] *= 0.5 / w[~kind].sum()
            crops.ep_w = w / w.sum()
    bags = Bags(train_s, seed)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.wd)
    pw = torch.tensor(crops.pos_weight, device=DEV)
    curve, states = [], []
    for ep in range(epochs):
        model.train()
        for _ in range(args.steps):
            loss = torch.zeros((), device=DEV)
            if crops.ep:
                x, y, m = (torch.from_numpy(a).to(DEV) for a in crops.episode(args.batch))
                z, _, _ = model(x)
                l = nn.functional.binary_cross_entropy_with_logits(z, y, pos_weight=pw, reduction="none")
                loss = loss + (l * m).sum() / m.sum().clamp_min(1)
            if bags.bags and args.mu > 0:
                x, y, m = (torch.from_numpy(a).to(DEV) for a in bags.sample(args.batch_bag))
                z, _, _ = model(x)
                pooled, ok = topk_mean(z, m)
                if ok.any():
                    loss = loss + args.mu * nn.functional.binary_cross_entropy_with_logits(pooled[ok], y[ok])
            if crops.fa and args.lam > 0:
                x, y, m = (torch.from_numpy(a).to(DEV) for a in crops.fatigue(args.batch_fatigue))
                _, zf, _ = model(x)
                mf = m.float()
                zbar = (zf * mf).sum(1) / mf.sum(1).clamp_min(1)
                loss = loss + args.lam * nn.functional.binary_cross_entropy_with_logits(zbar, y)
            opt.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
        states.append({k: v.detach().cpu().clone() for k, v in model.state_dict().items()})
        if val_s is not None:
            v = val_score(val_s, predict(model, val_s), args.lam > 0)
            curve.append({"epoch": ep + 1, **v})
            print(f"    epoch {ep + 1:2d} loss {loss.item():.3f} val {json.dumps({k: round(x, 3) for k, x in v.items() if x is not None})}",
                  flush=True)
    return model, curve, states, bags.groups


# ---------- evaluation ----------
def evaluate(test_s: list[dict], z: dict, thr: float, zf: dict | None) -> dict:
    """All test metrics from offset-corrected episode scores z and the fold's threshold."""
    res = {}
    framed = [s for s in test_s if s["source"] == "nthu" and s.get("label_kind", "frame") == "frame"]
    for person in sorted({s["person"] for s in framed}):
        ss = [s for s in framed if s["person"] == person]
        pm = person_metrics(ss, {s["session"]: z[s["session"]] for s in ss}, thr)
        alert = {s["session"]: tank((z[s["session"]] > thr) & s["found"]) >= THRESHOLD_LV1 for s in ss}
        res.setdefault("nthu_framed", {})[person] = {"auc": pm["auc"], **tank_metrics(ss, alert)}
    res["nthu_weak"] = nthu18_weak_metrics(test_s, z, thr)
    res["sust"] = sust_metrics(test_s, z, thr, zf)
    uta = [s for s in test_s if s["source"] == "uta"]
    if uta:
        alert = {s["session"]: tank((z[s["session"]] > thr) & s["found"]) >= THRESHOLD_LV1 for s in uta}
        res["uta_alert_warnings_per_h"] = tank_metrics(uta, alert)["uta_alert_false_alerts_per_h"]
    return res


def outer_fold(k: int, test_p: set, train_p: set, sessions: list[dict], args) -> dict:
    keep = arm_train_filter(args.arm)
    train_s = [s for s in sessions if s["person"] in train_p and keep(s)]
    test_s = [s for s in sessions if s["person"] in test_p]
    inner = folds_v3([s for s in sessions if s["person"] in train_p and not test_only(s)], 3)
    if args.quick:
        inner = inner[:1]
    curves, inner_runs = [], []
    for j, (val_p, fit_p) in enumerate(inner):
        val_s = [s for s in sessions if s["person"] in val_p and not test_only(s)]
        print(f"  outer {k} inner {j}: val {len(val_p)} people", flush=True)
        model, curve, states, _ = train([s for s in train_s if s["person"] in fit_p], args.epochs, args, val_s,
                                        seed=1000 * args.seed + 10 * k + j)
        curves.append(curve)
        inner_runs.append((val_s, model, states))
    mean_curve = np.nanmean([[c["score"] for c in cv] for cv in curves], axis=0)
    best = int(np.nanargmax(mean_curve)) + 1
    awake, ze, ye = [], [], []
    for val_s, model, states in inner_runs:
        model.load_state_dict(states[best - 1])
        p = predict(model, val_s)
        off = offsets(val_s, p)
        z = {key: p[key][0] - off[key] for key in off}
        awake.append(awake_scores(val_s, z))
        for s in val_s:
            if s["source"] != "uta":
                m = s["found"] & ~np.isnan(s["target"])
                ze.append(p[s["session"]][0][m]), ye.append(s["target"][m])
    thr = float(np.quantile(np.concatenate(awake), 1 - TARGET_FPR))
    t_ep = fit_temperature(np.concatenate(ze), np.concatenate(ye))
    print(f"  outer {k}: best epoch {best}, offset threshold {thr:.2f}, T_episode {t_ep:.2f}", flush=True)
    model, _, _, groups = train(train_s, best, args, seed=1000 * args.seed + 10 * k + 9)
    p = predict(model, test_s)
    off = offsets(test_s, p)
    z = {key: p[key][0] - off[key] for key in off}
    res = {"fold": k, "test_people": sorted(test_p), "best_epoch": best, "inner_curve": [round(float(v), 4) for v in mean_curve],
           "inner_curves": curves, "threshold_offset_logit": thr, "t_episode": t_ep, "bag_groups": groups,
           **evaluate(test_s, z, thr, {key: v[1] for key, v in p.items()})}
    if args.lam > 0:
        res["uta_fatigue_head"] = fatigue_eval(test_s, p, head=1)
    np.savez_compressed(args.out / f"fold{k}_pred.npz",
                        **{s["session"]: np.stack(p[s["session"]]).astype(np.float16) for s in test_s})
    torch.save({"state_dict": model.state_dict(), "t_episode": t_ep, "threshold_offset_logit": thr,
                "hidden": args.hidden, "arm": args.arm, "seed": args.seed, "test_people": sorted(test_p)},
               args.out / f"fold{k}.pt")
    return res


def b0_fold(k: int, test_p: set, train_p: set, sessions: list[dict], args) -> dict:
    """The rule: fitted on the training side's frame targets (framed + weak awake / nodding frames)."""
    train_s = [s for s in sessions if s["person"] in train_p and s["source"] == "nthu"]
    test_s = [s for s in sessions if s["person"] in test_p and s["source"] != "own"]
    b0 = fit_b0(train_s)
    z_train = {s["session"]: b0(s) for s in train_s}
    zt = {s["session"]: b0(s) for s in sessions if s["person"] in train_p and s["source"] in ("nthu", "sust")
          and not test_only(s)}
    thr = float(np.quantile(awake_scores([s for s in sessions if s["session"] in zt], zt), 1 - TARGET_FPR))
    z = {s["session"]: b0(s) for s in test_s}
    del z_train
    return {"fold": k, "test_people": sorted(test_p), "b0": getattr(b0, "info", {}), "threshold": thr,
            **evaluate(test_s, z, thr, None)}


# ---------- summary ----------
def summarize(results: list[dict]) -> dict:
    def mean(vals):
        v = [x for x in vals if x is not None]
        return round(float(np.mean(v)), 3) if v else None
    fr = [m for r in results for m in r.get("nthu_framed", {}).values()]
    wk = [r["nthu_weak"] for r in results if r.get("nthu_weak", {}).get("sequences")]
    su = [r["sust"] for r in results if r.get("sust")]
    beh = lambda b, key: mean([w["by_behavior"].get(b, {}).get(key) for w in wk])
    return {
        "nthu_framed_auc": mean([m["auc"] for m in fr]),
        "nthu_framed_event_recall": mean([m["event_recall"] for m in fr]),
        "nthu_framed_detect_s": mean([m["detect_s_median"] for m in fr]),
        "nthu_framed_warnings_per_h": mean([m["nthu_false_alerts_per_h"] for m in fr]),
        "nthu_weak_seq_auc": mean([w["sequence_auc_sleepy_vs_nonsleepy"] for w in wk]),
        "nthu_weak_sleepy_reach_warning": beh("sleepyCombination", "reached_warning"),
        "nthu_weak_slowblink_reach_warning": beh("slowBlinkWithNodding", "reached_warning"),
        "nthu_weak_nonsleepy_reach_warning": beh("nonsleepyCombination", "reached_warning"),
        "nthu_weak_nonsleepy_warnings_per_h": beh("nonsleepyCombination", "warning_edges_per_h"),
        "sust_clip_auc": mean([s["clip_auc_episode"] for s in su]),
        "sust_people_auc_over_0.5": f"{sum(s['people_auc_over_0.5'] for s in su)}/{sum(s['people_with_both'] for s in su)}",
        "sust_drowsy_reach_warning": mean([s["drowsy_clips_reached_warning"] for s in su]),
        "sust_notdrowsy_warnings_per_h": mean([s["notdrowsy_warning_edges_per_h"] for s in su]),
        "uta_fatigue_window_auc": mean([r.get("uta_fatigue_head", {}).get("window_auc") for r in results]),
        "uta_alert_warnings_per_h": mean([r.get("uta_alert_warnings_per_h") for r in results]),
        "best_epochs": [r.get("best_epoch") for r in results],
    }


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--arm", choices=ARMS, required=True)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--epochs", type=int, default=12)
    ap.add_argument("--steps", type=int, default=100, help="steps per epoch")
    ap.add_argument("--batch", type=int, default=64)
    ap.add_argument("--batch-bag", type=int, default=64)
    ap.add_argument("--batch-fatigue", type=int, default=16)
    ap.add_argument("--lr", type=float, default=2e-3)
    ap.add_argument("--hidden", type=int, default=48)
    ap.add_argument("--dropout", type=float, default=0.3)
    ap.add_argument("--wd", type=float, default=5e-2)
    ap.add_argument("--lam", type=float, default=1.0, help="weight of the UTA fatigue loss (arm D forces 0)")
    ap.add_argument("--mu", type=float, default=1.0, help="weight of the bag loss")
    ap.add_argument("--folds", type=str, default="", help="comma list of outer folds to run")
    ap.add_argument("--quick", action="store_true", help="smoke test: fold 0, 1 inner fold, 2 epochs x 5 steps")
    ap.add_argument("--final", action="store_true",
                    help="final model: train on every person (inner 3 folds still pick epoch and threshold); "
                         "tests only the test-only people (SUST16); writes final.pt / final_pred.npz")
    args = ap.parse_args()
    if args.arm == "D":
        args.lam = 0.0
    if args.quick:
        args.epochs, args.steps = 2, 5
    args.out.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    sessions = [s for s in load_all(uta=True, nthu18=True, sust=True) if s["source"] != "own"]
    add_v3_labels(sessions)
    outer = folds_v3(sessions, 6)
    print(f"arm {args.arm} seed {args.seed}: {len(sessions)} sessions, {len({s['person'] for s in sessions})} people, "
          f"device {DEV}, params {n_params(EyeGRU(n_hid=args.hidden))}, load {time.time() - t0:.0f} s", flush=True)
    for i, (t, _) in enumerate(outer):
        print(f"  fold {i}: {sorted(p for p in t if not p.startswith('UTA'))} + {sum(p.startswith('UTA') for p in t)} UTA",
              flush=True)
    if args.final:
        held = {s["person"] for s in sessions if test_only(s)}
        outer = outer + [(held, {s["person"] for s in sessions} - held)]
        print(f"  final: train on {len(outer[-1][1])} people, test only {sorted(held)}", flush=True)
    todo = [len(outer) - 1] if args.final else [0] if args.quick else [int(v) for v in args.folds.split(",")] if args.folds else range(len(outer))
    results = []
    for k in todo:
        test_p, train_p = outer[k]
        print(f"outer fold {k}", flush=True)
        results.append(b0_fold(k, test_p, train_p, sessions, args) if args.arm == "B0"
                       else outer_fold(k, test_p, train_p, sessions, args))
        report = {"args": {k_: str(v) for k_, v in vars(args).items()}, "summary": summarize(results),
                  "minutes": round((time.time() - t0) / 60, 1), "folds": results}
        (args.out / "report.json").write_text(json.dumps(report, indent=1, default=str), encoding="utf-8")
    if args.final:
        k = len(outer) - 1
        for ext in ("pt", "_pred.npz"):
            src = args.out / (f"fold{k}.pt" if ext == "pt" else f"fold{k}_pred.npz")
            src.rename(args.out / ("final.pt" if ext == "pt" else "final_pred.npz"))
    print(json.dumps(report["summary"], indent=1), flush=True)


if __name__ == "__main__":
    main()
