"""The person driving: profile, alert settings, learning and trip log.

Everything here runs on the camera loop's thread; the web page only queues actions."""
from __future__ import annotations

import json
import time

import numpy as np

from wakeguard import config as C
from wakeguard.console import say
from wakeguard.events import trips
from wakeguard.events.log import EventLog
from wakeguard.events.photos import Photos
from wakeguard.learning import bandit as rl
from wakeguard.monitor import FrameOut, Monitor
from wakeguard.rules.drowsiness import DEFAULT_ARM
from wakeguard.web.state import Profiles


class Driver:
    """The current driver: profile, settings, learning and trip log."""

    def __init__(self, mon: Monitor, profiles: Profiles, name: str, muted: bool, source: str,
                 rng: np.random.Generator | None = None, photos: Photos | None = None):
        self.mon, self.profiles, self.source = mon, profiles, source
        self.rng = rng or np.random.default_rng()
        self.photos = photos or Photos()
        self._now = 0.0
        self._onsets: list[tuple[float, str]] = []
        self._pending: dict[int, tuple[float, str]] = {}  # alert_id -> (time, answer)
        self._closure_counted = False
        self.log: EventLog | None = None
        self._trip_t0 = 0.0
        self.muted = muted
        self._unsaved = False  # True: profile kept in memory only
        try:
            self.profile = profiles.load(name)
        except (OSError, ValueError) as e:
            say(f"profile {name!r} not loaded ({e}): a temporary one is used, nothing learned in it is kept")
            self.profile, self._unsaved = profiles._new(name), True
        self._save_profile()
        self._load_bandit()
        self._load_rules()
        self.last_alert: dict | None = None

    @property
    def is_new(self) -> bool:
        """Never calibrated: the app explains calibration first."""
        return not self.profile.get("last_calibrated")

    def _save_profile(self) -> None:
        """Saves the profile; a write error is reported, not raised."""
        if self._unsaved:
            return
        try:
            self.profiles.save(self.profile)
        except OSError as e:
            say(f"profile not saved: {e}")

    # --- driver settings ---
    def _load_rules(self) -> None:
        """Loads the driver's alert settings; a bad value falls back to the default."""
        saved = self.profile.get("rules")
        if not isinstance(saved, dict):
            saved = {}
        r = self.mon.rules
        on = saved.get("distraction_alert")
        r.distraction_alerts = on if isinstance(on, bool) else C.DISTRACTION_ALERTS
        try:
            r.distraction.need_s = saved.get("distraction_s", C.DISTRACT_S)
        except (ValueError, TypeError):
            r.distraction.need_s = C.DISTRACT_S
        try:
            r.yawn.need = saved.get("yawn_count", C.YAWN_COUNT)
        except (ValueError, TypeError):
            r.yawn.need = C.YAWN_COUNT

    def rules_settings(self) -> dict:
        r = self.mon.rules
        return {"distraction_alert": r.distraction_alerts, "distraction_s": r.distraction.need_s, "yawn_count": r.yawn.need,
                "distraction_choices": list(C.DISTRACT_S_CHOICES), "yawn_choices": list(C.YAWN_COUNT_CHOICES)}

    def _set_rules(self, act: dict) -> None:
        """Applies and saves settings changed in the app."""
        r = self.mon.rules
        if "distraction_alert" in act:
            r.distraction_alerts = act["distraction_alert"]
        if "distraction_s" in act:
            r.distraction.need_s = act["distraction_s"]
        if "yawn_count" in act:
            r.yawn.need = act["yawn_count"]
        self.profile["rules"] = {"distraction_alert": r.distraction_alerts, "distraction_s": r.distraction.need_s,
                                 "yawn_count": r.yawn.need}
        self._save_profile()

    # --- learning: only chooses the L1 arm, never touches L2/L3 ---
    def _load_bandit(self) -> None:
        self.bandit = rl.Bandit.from_dict(self.profile.get("bandit"), self.rng)
        self._refresh_probs()

    def _refresh_probs(self) -> None:
        self.probs = (self.bandit.probs() if C.RL_ENABLED
                      else {a: float(a == DEFAULT_ARM) for a in self.bandit.arms})

    def learning_status(self) -> dict:
        return {"arm": self.mon.rules.drowsy.active, "probs": self.probs, "updates": self.bandit.updates}

    def _update(self, driver: str, rewards: dict, revert: dict | None = None) -> dict:
        """Applies rewards to one driver's bandit and saves it."""
        current = driver == self.profile["name"]
        prof = self.profile if current else self.profiles.load(driver)
        b = self.bandit if current else rl.Bandit.from_dict(prof.get("bandit"), self.rng)
        if revert:
            b.revert(revert)
        b.update(rewards)
        prof["bandit"] = b.to_dict()
        if current:
            self._save_profile()
            self._refresh_probs()
        else:
            self.profiles.save(prof)
        return {"arms": rewards, **({"reverted": revert} if revert else {}), "posterior": prof["bandit"]["arms"]}

    def _review_update(self, path, driver: str, alert_id: int, value: str, onsets, t_alert: float) -> dict | None:
        """Learns from one answer; a changed answer replaces the earlier one."""
        done = [r for r in trips._records(path) if r.get("type") == "rl_update" and r.get("alert_id") == alert_id]
        if done and done[-1].get("value") == value:
            return None
        info = self._update(driver, rl.review_rewards(onsets, t_alert, value), done[-1]["arms"] if done else None)
        return {"reason": f"review_{value}", "alert_id": alert_id, "value": value, **info}

    def _review(self, t: float, trip_id: str, alert_id: int, value: str) -> None:
        """Handles a correct/wrong answer to an L1 alert. During the trip it waits until RL_WINDOW_S after the alert."""
        path = trips.trip_path(C.LOG_DIR, trip_id)
        if path is None:
            return
        records = trips._records(path)
        onsets, alerts = rl.parse_log(records)
        t_alert, level = alerts[alert_id]
        driver = records[0].get("driver")
        if level != "L1" or not driver:
            return
        if self.log is not None and path == self.log.path:
            self._pending[alert_id] = (t_alert, value)
            self._mature(t)
            return
        info = self._review_update(path, driver, alert_id, value, onsets, t_alert)
        if info is not None:  # the trip is over, so no trip time
            with open(path, "a", encoding="utf-8") as f:
                f.write(json.dumps({"type": "rl_update", "wall": time.strftime("%Y-%m-%dT%H:%M:%S"), **info},
                                   ensure_ascii=False) + "\n")

    def _mature(self, t: float, everything: bool = False) -> None:
        """Learns from the answers that have waited long enough."""
        if self.log is None:
            return
        for alert_id, (t_alert, value) in list(self._pending.items()):
            if everything or t >= t_alert + C.RL_WINDOW_S:
                del self._pending[alert_id]
                info = self._review_update(self.log.path, self.profile["name"], alert_id, value, self._onsets, t_alert)
                if info is not None:
                    self.log.record(t, "rl_update", **info)

    def _learn_frame(self, o: FrameOut) -> None:
        """Collects L1 events and learns once from each L2/L3 closure."""
        if self.log is None:
            return
        self._onsets += [(o.t, e) for e in o.onsets if e.startswith("L1:")]
        if self.mon.rules.micro.level == 0:
            self._closure_counted = False
        if ("L2" in o.onsets or "L3" in o.onsets) and not self._closure_counted and self.mon.sm.runs_l1:
            self._closure_counted = True
            info = self._update(self.profile["name"], rl.closure_rewards(self._onsets, o.t))
            self.log.record(o.t, "rl_update", reason="closure", **info)
        self._mature(o.t)

    def _flush_reviews(self) -> None:
        """Learns from all waiting answers now (the trip is ending)."""
        if self.log is None:
            return
        try:
            self._mature(self._now, everything=True)
        except (OSError, ValueError, KeyError, TypeError) as e:
            say(f"learning update failed: {e}")
        self._pending.clear()

    # --- trips ---
    def start_trip(self, t: float) -> None:
        """The bandit picks the L1 arm, then the trip log opens."""
        self.photos.clear()
        self._refresh_probs()
        arm = self.bandit.sample() if C.RL_ENABLED else DEFAULT_ARM
        self.mon.rules.drowsy.active = arm
        self._onsets, self._pending, self._closure_counted = [], {}, False
        self.log = EventLog(source=self.source, active_arm=self.mon.rules.drowsy.active, driver=self.profile["name"])
        self._trip_t0 = t
        if C.RL_ENABLED:
            self.log.record(t, "rl_choice", arm=arm, probs=self.probs)
            say(f"learning: arm {arm}, selection probabilities {self.probs}")
        if self.muted:
            self.log.user(t, "mute", profile=self.profile["name"])
        self.profile["trips"] = int(self.profile.get("trips", 0)) + 1
        say(f"trip started: {self.log.path}")

    def end_trip(self) -> None:
        """Finishes learning and closes the trip log."""
        if self.log is None:
            return
        self._flush_reviews()
        summary = self.log.close()
        say(f"trip ended: {self.log.path}  summary: {summary}")
        self.log = None

    def trip_status(self, t: float) -> dict | None:
        if self.log is None:
            return None
        return {"trip_id": self.log.path.stem, "elapsed_s": round(t - self._trip_t0, 1), "counts": dict(self.log.alerts)}

    def record(self, t: float, type_: str, **info) -> None:
        if self.log is not None:
            self.log.record(t, type_, **info)

    # --- per frame and per action ---
    def note_frame(self, o: FrameOut, ms: float) -> None:
        """After each frame: remember the last alert, start a trip once calibrated, write the log, learn."""
        self._now = o.t
        if o.command.kind in ("drowsy", "microsleep", "sleep", "distracted", "yawn") and (
                self.last_alert is None or self.last_alert["kind"] != o.command.kind or o.onsets):
            self.last_alert = {"kind": o.command.kind, "t": round(o.t, 2), "events": list(o.onsets)}
        if "calibrated" in o.onsets and self.mon.base is not None:
            if self.log is None:
                self.start_trip(o.t)
            self.profile["last_baseline"] = [round(float(v), 5) for v in self.mon.base]
            self.profile["last_calibrated"] = time.strftime("%Y-%m-%dT%H:%M:%S")
            self._save_profile()
        if self.log is not None:
            first = sum(self.log.alerts.values())  # the number of the next alert
            self.log.frame(o, ms)
            levels = [v for e in o.onsets if (v := trips.alert_level(e, self.log.active_arm))]
            for n, level in enumerate(levels, first):
                self.photos.keep(self.log.path.stem, n, level, o.t)
            if C.RL_ENABLED:
                try:
                    self._learn_frame(o)
                except (OSError, ValueError, KeyError, TypeError) as e:
                    say(f"learning update failed: {e}")

    def apply(self, t: float, act: dict) -> None:
        """Carries out one button press from the web page."""
        a = act["action"]
        if a == "review":
            try:
                trips.append_review(C.LOG_DIR, act["trip_id"], act["alert_id"], act["value"])
            except (OSError, ValueError) as e:
                say(f"review not saved: {e}")
                return
            self.photos.drop(act["trip_id"], act["alert_id"])
            if C.RL_ENABLED:
                try:
                    self._review(t, act["trip_id"], act["alert_id"], act["value"])
                except (OSError, ValueError, KeyError, TypeError, IndexError) as e:
                    say(f"learning update failed: {e}")
            return
        if a == "start_trip":  # the log opens once calibrated, see note_frame
            if not self.mon.begin_trip(t):
                say("trip not started: a trip is running or the device has a fault")
            return
        if a == "end_trip" and not self.mon.end_trip(t):
            say("trip not ended: L2/L3 is sounding")
            return
        driver_before = self.profile["name"]
        if a == "mute":
            self.muted = True
        elif a == "unmute":
            self.muted = False
        elif a == "acknowledge":
            self.mon.rules.arbiter.acknowledge_l1()
        elif a == "recalibrate":
            self.mon.recalibrate(t)
        elif a == "set_rules":
            self._set_rules(act)
        elif a == "select_profile":
            new = self.profiles.load(act["name"])  # raises on a name clash
            changed = act["name"] != driver_before
            if changed:
                self._flush_reviews()
                self.last_alert = None
                self.photos.clear()
            self.profile, self._unsaved = new, False
            self._save_profile()
            self._load_bandit()
            self._load_rules()
            self.mon.recalibrate(t, new_driver=changed)
        info = {k: v for k, v in act.items() if k != "action"}
        if a == "feedback":
            o = self.mon.rules
            info.update(last_alert=self.last_alert, arm=o.drowsy.active, ema=None if self.mon.alarm.s is None
                        else round(float(self.mon.alarm.s), 3), l1_share=round(o.drowsy.share, 3))
        if self.log is not None:
            self.log.user(t, a, profile=self.profile["name"], **info)
        if a == "end_trip" or self.profile["name"] != driver_before:
            self.end_trip()
