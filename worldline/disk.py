"""A disk that forgets what was never synced.

Each process owns a :class:`Disk`. It survives crashes, with one rule taken
from real storage: a write is durable only after :meth:`Disk.fsync` returns.
Until then the write is visible to the process that made it (it is in the page
cache) and is lost if that process crashes.

That rule is where a whole family of distributed-systems bugs lives: a server
that acknowledges before syncing, crashes, and comes back having forgotten a
promise it already made.

Two kinds of storage are offered, which is all a replicated log needs:

* a key-value file for small metadata (``put`` / ``get``), and
* named append-only logs (``append`` / ``truncate`` / ``entries``).

Stored values are shared by reference between the cached and the durable copy,
so store immutable values (ints, strings, tuples, frozen dataclasses).
"""

from __future__ import annotations

import asyncio
from dataclasses import dataclass
from typing import Any

from .rng import Rng


@dataclass(frozen=True)
class DiskConfig:
    #: How long an fsync takes, uniform in ``[lo, hi]`` microseconds.
    fsync_us: tuple[int, int] = (300, 1_500)


class _Log:
    """One append-only log: the cached view, the durable view, and how much agrees."""

    __slots__ = ("cached", "durable", "agree")

    def __init__(self) -> None:
        self.cached: list[Any] = []
        self.durable: list[Any] = []
        #: ``cached[:agree]`` and ``durable[:agree]`` are known to be identical,
        #: so syncing or crashing only has to touch what comes after.
        self.agree = 0


class Disk:
    """Durable storage for one simulated process."""

    def __init__(self, rng: Rng, config: DiskConfig | None = None) -> None:
        self._rng = rng
        self._config = config or DiskConfig()
        self._cached: dict[str, Any] = {}
        self._durable: dict[str, Any] = {}
        self._dirty: dict[str, None] = {}  # insertion-ordered set of unsynced keys
        self._logs: dict[str, _Log] = {}
        #: Number of fsync calls that completed (a cheap cost metric).
        self.syncs = 0

    # ── Key-value file ────────────────────────────────────────────────────

    def get(self, key: str, default: Any = None) -> Any:
        return self._cached.get(key, default)

    def put(self, key: str, value: Any) -> None:
        self._cached[key] = value
        self._dirty[key] = None

    # ── Append-only logs ──────────────────────────────────────────────────

    def _log(self, name: str) -> _Log:
        log = self._logs.get(name)
        if log is None:
            log = self._logs[name] = _Log()
        return log

    def entries(self, name: str) -> list[Any]:
        """The log as this process currently sees it. Treat it as read-only."""
        return self._log(name).cached

    def append(self, name: str, entry: Any) -> None:
        self._log(name).cached.append(entry)

    def truncate(self, name: str, length: int) -> None:
        """Drop every entry from index ``length`` on."""
        log = self._log(name)
        if length < len(log.cached):
            del log.cached[length:]
            if length < log.agree:
                log.agree = length

    # ── Durability ────────────────────────────────────────────────────────

    @property
    def dirty(self) -> bool:
        """True while something written has not been synced."""
        if self._dirty:
            return True
        return any(
            log.agree != len(log.cached) or log.agree != len(log.durable)
            for log in self._logs.values()
        )

    async def fsync(self) -> None:
        """Make everything written so far durable.

        The call takes simulated time. If the process crashes while it is
        waiting here, nothing from this sync is durable.
        """
        lo, hi = self._config.fsync_us
        delay_us = self._rng.randint(lo, hi)
        if delay_us > 0:
            await asyncio.sleep(delay_us / 1_000_000)
        self.sync_now()

    def sync_now(self) -> None:
        """Make everything durable instantly (setup code and tests)."""
        for key in self._dirty:
            self._durable[key] = self._cached[key]
        self._dirty.clear()
        for log in self._logs.values():
            if log.agree != len(log.durable) or log.agree != len(log.cached):
                del log.durable[log.agree:]
                log.durable.extend(log.cached[log.agree:])
                log.agree = len(log.cached)
        self.syncs += 1

    def crash(self) -> None:
        """Forget every write that was not synced. Called by the world on a crash."""
        self._cached = dict(self._durable)
        self._dirty.clear()
        for log in self._logs.values():
            if log.agree != len(log.cached) or log.agree != len(log.durable):
                del log.cached[log.agree:]
                log.cached.extend(log.durable[log.agree:])
                log.agree = len(log.durable)

    def durable_entries(self, name: str) -> list[Any]:
        """What would survive a crash right now (for checkers, not for nodes)."""
        return self._log(name).durable

    def durable_get(self, key: str, default: Any = None) -> Any:
        """The synced value of a key (for checkers, not for nodes)."""
        return self._durable.get(key, default)
