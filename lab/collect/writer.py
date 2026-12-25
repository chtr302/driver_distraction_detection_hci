"""Session files: CSV written by a background thread, meta.json, subject registry.

Spec: docs/design/data-collection.md, sections 4 and 8.
"""
from __future__ import annotations

import json
import queue
import threading
import time
from pathlib import Path

from lab.collect.schema import header_line

FLUSH_EVERY_S = 1.0


class SubjectRegistry:
    """Name -> anonymous subject_id. Lives only on the device (data/ is git-ignored); never written to CSV/meta."""

    def __init__(self, path: Path):
        self.path = path
        self._lock = threading.Lock()

    def _load(self) -> dict[str, str]:
        if self.path.exists():
            return json.loads(self.path.read_text(encoding="utf-8"))
        return {}

    def names(self) -> list[str]:
        with self._lock:
            return sorted(self._load())

    def id_for(self, name: str) -> str:
        name = " ".join(name.split())
        if not name:
            raise ValueError("empty name")
        with self._lock:
            reg = self._load()
            key = next((k for k in reg if k.casefold() == name.casefold()), None)
            if key is not None:
                return reg[key]
            new_id = f"S{len(reg) + 1:02d}"
            reg[name] = new_id
            self.path.parent.mkdir(parents=True, exist_ok=True)
            tmp = self.path.with_suffix(".tmp")
            tmp.write_text(json.dumps(reg, ensure_ascii=False, indent=2), encoding="utf-8")
            tmp.replace(self.path)
            return new_id


class SessionWriter:
    """Appends CSV lines from a queue; `.partial` until close(complete=True)."""

    def __init__(self, sessions_dir: Path, subject_id: str, session_id: str):
        self.dir = sessions_dir / subject_id
        self.dir.mkdir(parents=True, exist_ok=True)
        self.csv_path = self.dir / f"{session_id}.csv"
        self.partial_path = self.dir / f"{session_id}.csv.partial"
        self.meta_path = self.dir / f"{session_id}.meta.json"
        for p in (self.csv_path, self.partial_path, self.meta_path):
            if p.exists():
                raise FileExistsError(f"refusing to overwrite {p}")
        self._file = open(self.partial_path, "x", encoding="utf-8", newline="")
        self._file.write(header_line())
        self._queue: queue.Queue[str | None] = queue.Queue()
        self._thread = threading.Thread(target=self._run, daemon=True)
        self._thread.start()
        self.rows_written = 0

    def write(self, line: str) -> None:
        self._queue.put(line)

    def _run(self) -> None:
        last_flush = time.monotonic()
        while True:
            try:
                line = self._queue.get(timeout=FLUSH_EVERY_S)
            except queue.Empty:
                line = ""
            if line is None:
                break
            if line:
                self._file.write(line)
                self.rows_written += 1
            if time.monotonic() - last_flush >= FLUSH_EVERY_S:
                self._file.flush()
                last_flush = time.monotonic()
        self._file.flush()
        self._file.close()

    def write_meta(self, meta: dict) -> None:
        tmp = self.meta_path.with_suffix(".tmp")
        tmp.write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")
        tmp.replace(self.meta_path)

    def close(self, complete: bool) -> Path:
        self._queue.put(None)
        self._thread.join(timeout=10)
        if complete:
            self.partial_path.replace(self.csv_path)
            return self.csv_path
        return self.partial_path
