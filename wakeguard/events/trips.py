"""Reads trip logs for the web page and adds the driver's answers.
Alerts are numbered in time order (alert_id)."""
from __future__ import annotations

import json
import re
import time
from pathlib import Path

ID_RE = re.compile(r"trip_[A-Za-z0-9_]+")
REVIEWS = ("correct", "wrong")


LEVELS = ("L1", "L2", "L3", "yawn", "distraction")


def alert_level(onset: str, active_arm: str | None) -> str | None:
    """Alert level of an event; None if the driver was not alerted."""
    if onset in ("L2", "L3"):
        return onset
    if onset == "yawn_alert":
        return "yawn"
    if onset == "distraction_alert":
        return "distraction"
    return "L1" if onset == f"L1:{active_arm}" else None


def _records(path: Path) -> list[dict]:
    """All readable records; a damaged line is skipped."""
    out = []
    for line in path.read_text(encoding="utf-8", errors="replace").splitlines():
        try:
            rec = json.loads(line)
        except ValueError:
            continue
        if isinstance(rec, dict):
            out.append(rec)
    return out


def _seconds(v: float) -> str:
    return f"{v:.1f}".replace(".", ",") + " s"


def _parse(path: Path) -> dict | None:
    """One log file -> trip with its alerts, answers and counts."""
    recs = _records(path)
    if not recs or recs[0].get("type") != "trip_start" or "trip_id" not in recs[0]:
        return None
    start = recs[0]
    alerts: list[dict] = []
    open_closures: list[dict] = []  # waiting for their closure length
    reviews: dict = {}
    end = None
    for r in recs[1:]:
        kind = r.get("type")
        if kind == "event":
            for onset in r.get("events", []):
                level = alert_level(onset, start.get("active_arm"))
                if level is None:
                    continue
                a = {"alert_id": len(alerts), "wall": r.get("wall"), "level": level, "detail": "", "review": None}
                if level == "L1" and "l1_share" in r:
                    a["detail"] = f"dấu hiệu buồn ngủ {r['l1_share']:.0%} thời gian gần đây"
                elif level == "yawn" and r.get("yawns"):
                    a["detail"] = f"{r['yawns']} lần ngáp trong 10 phút"
                elif level == "distraction" and r.get("distraction_s"):
                    a["detail"] = f"không nhìn đường ≥ {_seconds(r['distraction_s'])}"
                elif level in ("L2", "L3"):
                    if r.get("closed_s"):
                        a["detail"] = f"nhắm mắt ≥ {_seconds(r['closed_s'])}"
                    open_closures.append(a)
                alerts.append(a)
        elif kind == "closure":
            for a in open_closures:
                a["detail"] = f"nhắm mắt {_seconds(r['closed_s'])}"
            open_closures = []
        elif kind == "review":
            reviews[r.get("alert_id")] = r.get("value")
        elif kind == "trip_end":
            end = r
    for a in alerts:
        a["review"] = reviews.get(a["alert_id"])
    if end is not None:
        duration = end.get("duration_s", 0.0)
    else:  # still running or cut off
        ts = [r["t"] for r in recs[1:] if "t" in r]
        duration = round(ts[-1] - ts[0], 1) if ts else 0.0
    counts = {level: sum(a["level"] == level for a in alerts) for level in LEVELS}
    return {"trip_id": start["trip_id"], "start": start.get("wall"), "duration_s": duration,
            "driver": start.get("driver"), "counts": counts, "open": end is None, "alerts": alerts}


def trip_path(log_dir: Path, trip_id: str) -> Path | None:
    """File of a trip, None for an unknown or unsafe id."""
    if not ID_RE.fullmatch(trip_id):
        return None
    p = Path(log_dir) / f"{trip_id}.jsonl"
    return p if p.is_file() else None


def get_trip(log_dir: Path, trip_id: str) -> dict | None:
    p = trip_path(log_dir, trip_id)
    return None if p is None else _parse(p)


def list_trips(log_dir: Path) -> list[dict]:
    """All trips, newest first, without their alerts."""
    found = [t for t in (_parse(p) for p in Path(log_dir).glob("trip_*.jsonl")) if t is not None]
    for t in found:
        del t["alerts"]
    return sorted(found, key=lambda t: (t["start"] or "", t["trip_id"]), reverse=True)


def append_review(log_dir: Path, trip_id: str, alert_id: int, value: str) -> None:
    """Adds the answer "correct" or "wrong" to an alert."""
    path = trip_path(log_dir, trip_id)
    trip = None if path is None else _parse(path)
    if path is None or trip is None or not 0 <= alert_id < len(trip["alerts"]) or value not in REVIEWS:
        raise ValueError(f"no such alert or bad value: {trip_id} #{alert_id} {value!r}")
    rec = {"type": "review", "alert_id": alert_id, "value": value, "wall": time.strftime("%Y-%m-%dT%H:%M:%S")}
    with open(path, "a+b") as f:
        f.seek(-1, 2)
        sep = b"" if f.read(1) == b"\n" else b"\n"  # the last line may be cut off
        f.write(sep + (json.dumps(rec) + "\n").encode())
