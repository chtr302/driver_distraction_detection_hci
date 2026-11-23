"""Train and evaluate the two-head eye GRU (training machine / Kaggle; never on the Pi).

    python -m lab.training.train_gru --out runs/gru                       # 4 outer folds, report runs/gru/report.json
    python -m lab.training.train_gru --out runs/gru --quick               # smoke test: 1 fold, few steps
    WAKEGUARD_DATA=/kaggle/input/wakeguard-eye-inputs python -m lab.training.train_gru --out /kaggle/working/gru

Folds (person-disjoint): outer fold k tests NTHU person k + UTA official fold k (12 people) and trains on the rest.
UTA keeps its official folds (docs/design/pipeline-gru.md); NTHU has 4 people, so 4 folds.
Inside each outer fold, an inner 3-fold split of the training people (same scheme) picks the number of epochs,
the temperatures and the episode threshold, so nothing is tuned on the test people:
  - epochs: best mean inner validation score (mean of NTHU frame AUC and UTA 60 s window AUC);
  - threshold: 5% false-positive rate on pooled inner-validation NTHU awake frames (out-of-sample scores, unlike
    B0, whose rule has no training to overfit);
  - temperatures: minimum NLL on the same pooled inner-validation predictions.
Then the model is retrained on all training people for that many epochs and tested once.

Test metrics:
  NTHU (episode head): frame AUC, TPR/FPR, false alerts/h, event recall, time to detect (lab/training/eye_eval.py).
  UTA (fatigue head): 60 s windows, 30 s stride, first 60 s skipped; pooled window AUC drowsy vs alert, and how
    many people have drowsy windows above alert windows on average. The episode head's mean is reported too.
  UTA alert videos (episode head): false alerts per hour at the NTHU threshold - self-reported alert driving,
    the closest thing to "normal driving" in the data.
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

from lab.training.eye_dataset import load_all
from lab.training.eye_eval import person_metrics, threshold_at_fpr
from lab.training.gru_data import FACE, FPS, Crops, scaler
from lab.training.gru_model import EyeGRU, n_params

WIN_S, STRIDE_S, SKIP_S = 60.0, 30.0, 60.0
DEV = torch.device("cuda" if torch.cuda.is_available() else "cpu")


# ---------- folds ----------
def folds(sessions: list[dict]) -> list[tuple[set, set]]:
    """[(test people, train people)]: k-th NTHU person + UTA fold k+1 per fold, over the sources present."""
    nthu = sorted({s["person"] for s in sessions if s["source"] == "nthu"})
    uta_folds = sorted({s["uta_fold"] for s in sessions if s["source"] == "uta"})
    own = sorted({s["person"] for s in sessions if s["source"] == "own"})
    k = max(len(nthu), len(uta_folds))
    everyone = {s["person"] for s in sessions}
    out = []
    for i in range(k):
        test = set(nthu[i::k]) | set(own[i::k])
        test |= {s["person"] for s in sessions if s["source"] == "uta" and uta_folds and s["uta_fold"] == uta_folds[i % len(uta_folds)]}
        out.append((test, everyone - test))
    return out


# ---------- prediction ----------
@torch.no_grad()
def predict(model: EyeGRU, sessions: list[dict], batch: int = 16) -> dict[str, tuple[np.ndarray, np.ndarray]]:
    """Full-session run from h=0, as at runtime: session -> (episode logits, fatigue logits) per frame."""
    model.eval()
    out = {}
    order = sorted(sessions, key=lambda s: len(s["t_ms"]))
    for i in range(0, len(order), batch):
        part = order[i:i + batch]
        n = max(len(s["t_ms"]) for s in part)
        x = np.zeros((len(part), n, 15), np.float32)
        for j, s in enumerate(part):
            x[j, :len(s["t_ms"])] = s["x"]
        pe, pf, _ = model(torch.from_numpy(x).to(DEV))
        for j, s in enumerate(part):
            m = len(s["t_ms"])
            out[s["session"]] = (pe[j, :m].cpu().numpy(), pf[j, :m].cpu().numpy())
    return out


def sigmoid(z):
    return 1 / (1 + np.exp(-z))


def windows(s: dict, z: np.ndarray) -> list[float]:
    """Mean of z over 60 s windows (face-found, non-calibration frames)."""
    t, ok = s["t_ms"] / 1000, s["found"] & ~s["calib"]
    out = []
    for w0 in np.arange(t[0] + SKIP_S, t[-1] - WIN_S + 1e-9, STRIDE_S):
        m = ok & (t >= w0) & (t < w0 + WIN_S)
        if m.sum() >= 0.5 * WIN_S * FPS:
            out.append(float(z[m].mean()))
    return out


def fatigue_eval(sessions: list[dict], preds: dict, head: int = 1) -> dict:
    uta = [s for s in sessions if s["source"] == "uta" and not np.isnan(s["video_target"])]
    if not uta:
        return {}
    sc, y, per = [], [], {}
    for s in uta:
        w = windows(s, preds[s["session"]][head])
        sc += w
        y += [s["video_target"]] * len(w)
        per.setdefault(s["person"], {})[s["video_target"]] = np.mean(w) if w else np.nan
    both = [v for v in per.values() if 0.0 in v and 1.0 in v]
    return {"window_auc": float(roc_auc_score(y, sc)) if len(set(y)) == 2 else None, "windows": len(y),
            "people_drowsy_above_alert": int(sum(v[1.0] > v[0.0] for v in both)), "people": len(both)}


def episode_auc(sessions: list[dict], preds: dict) -> float | None:
    s, y = [], []
    for ses in sessions:
        if ses["source"] == "uta":
            continue
        m = ses["found"] & ~np.isnan(ses["target"])
        s.append(preds[ses["session"]][0][m])
        y.append(ses["target"][m])
    if not s:
        return None
    y = np.concatenate(y)
    return float(roc_auc_score(y, np.concatenate(s))) if len(np.unique(y)) == 2 else None


def uta_alert_false_alerts(sessions: list[dict], preds: dict, thr: float, temp: float) -> dict:
    alarms, secs = 0, 0.0
    for s in sessions:
        if s["source"] != "uta" or s["level"] != "alert":
            continue
        t = s["t_ms"] / 1000
        ok = s["found"] & ~s["calib"]
        on = sigmoid(preds[s["session"]][0] / temp) > thr
        on = np.where(s["found"], on, False)
        dt = np.diff(t, prepend=t[0])
        secs += float(dt[ok & (dt < 1)].sum())
        alarms += int((on[1:] & ~on[:-1] & ok[1:]).sum())
    return {"false_alerts_per_h": alarms / secs * 3600 if secs else None, "hours": secs / 3600}


def calib_offsets(sessions: list[dict], preds: dict) -> dict[str, float]:
    """Per-driver offset = median episode logit over that driver's calibration frames (start of the trip, awake),
    as the runtime can measure it. NTHU: the (subject, scenario) group shares the nonsleepyCombination calibration;
    UTA: each video has its own."""
    group = lambda s: s["session"].rsplit("_", 1)[0] if s["source"] == "nthu" else s["session"]
    base = {}
    for s in sessions:
        m = s["calib"] & s["found"]
        if m.any():
            base[group(s)] = float(np.median(preds[s["session"]][0][m]))
    return {s["session"]: base.get(group(s), np.nan) for s in sessions}


def fit_temperature(z: np.ndarray, y: np.ndarray) -> float:
    grid = np.exp(np.linspace(np.log(0.02), np.log(8), 61))
    nll = [np.mean(np.logaddexp(0, -z / T) * y + np.logaddexp(0, z / T) * (1 - y)) for T in grid]
    return float(grid[int(np.argmin(nll))])


# ---------- training ----------
def train(train_s: list[dict], epochs: int, args, val_s: list[dict] | None = None, seed: int = 0):
    """Returns (model, per-epoch validation curve, per-epoch state dicts)."""
    torch.manual_seed(seed)
    model = EyeGRU(n_hid=args.hidden, dropout=args.dropout).to(DEV)
    model.set_scaler(*scaler(train_s))
    crops = Crops(train_s, seed)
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
            if crops.fa:
                x, y, m = (torch.from_numpy(a).to(DEV) for a in crops.fatigue(args.batch_fatigue))
                _, zf, _ = model(x)
                mf = m.float()
                zbar = (zf * mf).sum(1) / mf.sum(1).clamp_min(1)  # mean logit over the crop
                loss = loss + args.lam * nn.functional.binary_cross_entropy_with_logits(zbar, y)
            opt.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
        states.append({k: v.detach().cpu().clone() for k, v in model.state_dict().items()})
        if val_s is not None:
            p = predict(model, val_s)
            a_ep, a_fa = episode_auc(val_s, p), fatigue_eval(val_s, p).get("window_auc")
            score = np.nanmean([v if v is not None else np.nan for v in (a_ep, a_fa)])
            curve.append({"epoch": ep + 1, "episode_auc": a_ep, "fatigue_auc": a_fa, "score": float(score)})
            print(f"    epoch {ep + 1:2d} loss {loss.item():.3f} val episode {a_ep} fatigue {a_fa}", flush=True)
    return model, curve, states


def outer_fold(k: int, test_p: set, train_p: set, sessions: list[dict], args) -> dict:
    train_s = [s for s in sessions if s["person"] in train_p]
    test_s = [s for s in sessions if s["person"] in test_p]
    # inner folds over the training people
    curves, inner_preds = [], []
    inner = folds(train_s)
    for j, (val_p, fit_p) in enumerate(inner):
        print(f"  outer {k} inner {j}: val {sorted(p for p in val_p if not p.startswith('UTA'))} "
              f"+ {sum(p.startswith('UTA') for p in val_p)} UTA", flush=True)
        val_s = [s for s in train_s if s["person"] in val_p]
        model, curve, states = train([s for s in train_s if s["person"] in fit_p], args.epochs, args, val_s, seed=j)
        curves.append(curve)
        inner_preds.append((val_s, model, states))
    mean_curve = np.nanmean([[c["score"] for c in cv] for cv in curves], axis=0)
    best = int(np.nanargmax(mean_curve)) + 1
    # pooled out-of-sample inner predictions at the chosen epoch -> temperatures and threshold
    ze, ye, zf, yf, val_all, scores = [], [], [], [], [], {}
    for val_s, model, states in inner_preds:
        model.load_state_dict(states[best - 1])
        p = predict(model, val_s)
        for s in val_s:
            if s["source"] == "uta":
                if not np.isnan(s["video_target"]):
                    w = windows(s, p[s["session"]][1])
                    zf += w
                    yf += [s["video_target"]] * len(w)
            else:
                m = s["found"] & ~np.isnan(s["target"])
                ze.append(p[s["session"]][0][m])
                ye.append(s["target"][m])
                val_all.append(s)
                scores[s["session"]] = p[s["session"]][0]
    t_ep = fit_temperature(np.concatenate(ze), np.concatenate(ye)) if ze else 1.0
    t_fa = fit_temperature(np.array(zf), np.array(yf)) if zf else 1.0
    thr = threshold_at_fpr(val_all, {k_: sigmoid(v / t_ep) for k_, v in scores.items()}) if val_all else 0.5
    # same, on logits minus the per-driver calibration offset
    off = {}
    for val_s, model, states in inner_preds:
        model.load_state_dict(states[best - 1])
        p = predict(model, val_s)
        off.update({k_: v for k_, v in calib_offsets(val_s, p).items() if k_ in scores})
    thr_off = threshold_at_fpr(val_all, {k_: v - off[k_] for k_, v in scores.items()}) if val_all else 0.0
    print(f"  outer {k}: best epoch {best}, T_episode {t_ep:.2f}, T_fatigue {t_fa:.2f}, threshold {thr:.3f}", flush=True)
    # retrain on all training people, test once
    model, _, _ = train(train_s, best, args, seed=100 + k)
    p = predict(model, test_s)
    res = {"fold": k, "test_people": sorted(test_p), "best_epoch": best, "inner_curve": mean_curve.tolist(),
           "t_episode": t_ep, "t_fatigue": t_fa, "threshold": thr, "nthu": {}}
    for person in sorted(p_ for p_ in test_p if not p_.startswith("UTA")):
        ss = [s for s in test_s if s["person"] == person]
        res["nthu"][person] = person_metrics(ss, {s["session"]: sigmoid(p[s["session"]][0] / t_ep) for s in ss}, thr)
    res["uta_fatigue_head"] = fatigue_eval(test_s, p, head=1)
    res["uta_episode_head"] = fatigue_eval(test_s, p, head=0)
    res["uta_alert_episode_false_alerts"] = uta_alert_false_alerts(test_s, p, thr, t_ep)
    res["threshold_offset_logit"] = thr_off
    np.savez_compressed(args.out / f"fold{k}_pred.npz",
                        **{s["session"]: np.stack(p[s["session"]]).astype(np.float16) for s in test_s})
    torch.save({"state_dict": model.state_dict(), "t_episode": t_ep, "t_fatigue": t_fa, "threshold": thr,
                "threshold_offset_logit": thr_off, "hidden": args.hidden,
                "test_people": sorted(test_p)}, args.out / f"fold{k}.pt")
    return res


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--epochs", type=int, default=12)
    ap.add_argument("--steps", type=int, default=100, help="steps per epoch")
    ap.add_argument("--batch", type=int, default=64)
    ap.add_argument("--batch-fatigue", type=int, default=16)
    ap.add_argument("--lr", type=float, default=2e-3)
    ap.add_argument("--hidden", type=int, default=48)
    ap.add_argument("--dropout", type=float, default=0.3)
    ap.add_argument("--wd", type=float, default=5e-2)
    ap.add_argument("--lam", type=float, default=1.0, help="weight of the UTA fatigue loss")
    ap.add_argument("--with-own", action="store_true", help="add own sessions (labels need realigning, see doc)")
    ap.add_argument("--quick", action="store_true", help="smoke test: fold 0 only, 2 epochs x 5 steps")
    ap.add_argument("--folds", type=str, default="", help="comma list of outer folds to run, e.g. 0,2")
    args = ap.parse_args()
    if args.quick:
        args.epochs, args.steps = 2, 5
    args.out.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    sessions = [s for s in load_all(uta=True) if args.with_own or s["source"] != "own"]
    print(f"{len(sessions)} sessions, {len({s['person'] for s in sessions})} people, device {DEV}, "
          f"params {n_params(EyeGRU(n_hid=args.hidden))}, load {time.time() - t0:.0f} s", flush=True)
    todo = [0] if args.quick else [int(v) for v in args.folds.split(",")] if args.folds else None
    results = []
    for k, (test_p, train_p) in enumerate(folds(sessions)):
        if todo is not None and k not in todo:
            continue
        print(f"outer fold {k}: test {len(test_p)} people", flush=True)
        results.append(outer_fold(k, test_p, train_p, sessions, args))
        (args.out / "report.json").write_text(json.dumps({"args": {k_: str(v) for k_, v in vars(args).items()},
                                                          "folds": results}, indent=1), encoding="utf-8")
    nthu = [v for r in results for v in r["nthu"].values()]
    def mean(key):
        v = [x[key] for x in nthu if x.get(key) is not None]
        return round(float(np.mean(v)), 3) if v else None
    summary = {"nthu_" + key: mean(key) for key in ["auc", "tpr", "fpr", "false_alerts_per_h", "event_recall",
                                                   "detect_s_median"]}
    for head in ["uta_fatigue_head", "uta_episode_head"]:
        v = [r[head]["window_auc"] for r in results if r[head].get("window_auc") is not None]
        summary[head + "_window_auc_mean"] = round(float(np.mean(v)), 3) if v else None
        summary[head + "_people_drowsy_above_alert"] = f"{sum(r[head].get('people_drowsy_above_alert', 0) for r in results)}/{sum(r[head].get('people', 0) for r in results)}"
    v = [r["uta_alert_episode_false_alerts"]["false_alerts_per_h"] for r in results]
    summary["uta_alert_false_alerts_per_h_mean"] = round(float(np.mean([x for x in v if x is not None])), 2) if any(x is not None for x in v) else None
    summary["minutes"] = round((time.time() - t0) / 60, 1)
    report = {"args": {k_: str(v) for k_, v in vars(args).items()}, "summary": summary, "folds": results}
    (args.out / "report.json").write_text(json.dumps(report, indent=1), encoding="utf-8")
    print(json.dumps(summary, indent=1))


if __name__ == "__main__":
    main()
