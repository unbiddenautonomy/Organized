"""Files the worker writes while it must keep up with the feed.

Memory is the truth during a session and these files are its copy. A dashboard or
virus scanner can hold a file open for a moment, and on Windows that makes
replacing or appending to it fail. Such a failure must never reach the feed loop:
an exception there becomes a latched ``PIPELINE_ERROR`` that blocks every entry
for the rest of the day. So a failed write is logged, kept pending and retried.
"""

from __future__ import annotations

import json
import logging
import os
from pathlib import Path
import time
from typing import Any, Callable
import uuid

LOGGER = logging.getLogger("rv180weeks")
_QUICK_RETRIES = 3
_QUICK_DELAY = 0.005


class StateFile:
    """A JSON document replaced atomically, at most once per ``interval`` seconds."""

    def __init__(self, path: Path, build: Callable[[], Any], interval: float = 1.0) -> None:
        self.path = Path(path)
        self.build = build
        self.interval = float(interval)
        self.dirty = False
        self.failures = 0
        self._next = 0.0

    def mark(self) -> None:
        """The content changed; write it when the interval allows."""
        self.dirty = True
        self.flush()

    def save(self) -> bool:
        """Write now. An entry or exit must not wait for the interval."""
        self.dirty = True
        return self.flush(force=True)

    def flush(self, force: bool = False) -> bool:
        if not self.dirty:
            return True
        now = time.monotonic()
        if not force and now < self._next:
            return False
        self._next = now + self.interval
        temporary = self.path.with_name(f"{self.path.name}.{os.getpid()}.{uuid.uuid4().hex}.tmp")
        try:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            temporary.write_text(json.dumps(self.build(), indent=2, allow_nan=False), encoding="utf-8")
            for attempt in range(_QUICK_RETRIES):
                try:
                    os.replace(temporary, self.path)
                    break
                except PermissionError:
                    if attempt == _QUICK_RETRIES - 1:
                        raise
                    time.sleep(_QUICK_DELAY)
        except OSError as exc:
            self.failures += 1
            if self.failures == 1 or self.failures % 60 == 0:
                LOGGER.warning("could not save %s (%s); will retry", self.path.name, exc)
            return False
        finally:
            try:
                temporary.unlink(missing_ok=True)
            except OSError:
                pass
        self.dirty = False
        self.failures = 0
        return True


class Journal:
    """An append-only JSON-lines file whose failed lines stay queued, in order."""

    def __init__(self, path: Path, prepare: Callable[[Any], Any], limit: int = 5000) -> None:
        self.path = Path(path)
        self.prepare = prepare
        self.limit = int(limit)
        self.pending: list[str] = []

    def append(self, value: Any) -> None:
        self.pending.append(json.dumps(self.prepare(value), allow_nan=False) + "\n")
        self.flush()

    def flush(self) -> bool:
        if not self.pending:
            return True
        try:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            with self.path.open("a", encoding="utf-8") as handle:
                handle.write("".join(self.pending))
        except OSError as exc:
            if len(self.pending) in (1, 60) or len(self.pending) % 600 == 0:
                LOGGER.warning("could not append to %s (%s); will retry", self.path.name, exc)
            del self.pending[: -self.limit]
            return False
        self.pending.clear()
        return True
