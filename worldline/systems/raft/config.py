"""Timing and switches shared by the nodes and the clients of one cluster.

All durations are in microseconds of virtual time, like everything else in the
simulator. The defaults suit the default network (2 to 12 ms one way): a
heartbeat interval several times the round trip, and election timeouts several
times the heartbeat, as section 5.6 of the Raft paper asks for.
"""

from __future__ import annotations

from dataclasses import dataclass

from .bugs import CATALOGUE


@dataclass(frozen=True)
class RaftConfig:
    #: A leader that has sent its followers nothing for this long sends them
    #: AppendEntries, with or without entries: a heartbeat.
    heartbeat_us: int = 50_000
    #: A follower or candidate waits this long, uniform in ``(lo, hi)``, before
    #: it starts an election. Drawn afresh every time the timer is set (5.2).
    election_timeout_us: tuple[int, int] = (150_000, 300_000)
    #: Most log entries carried by one AppendEntries.
    max_batch: int = 32
    #: How long a client waits for a reply before it tries another node.
    client_attempt_us: int = 120_000
    #: How long a client keeps trying one operation before it gives up.
    client_deadline_us: int = 800_000
    #: Ids of the planted bugs to enable (see :mod:`worldline.systems.raft.bugs`).
    bugs: frozenset[str] = frozenset()

    def __post_init__(self) -> None:
        # A misspelt id would silently run the correct implementation and
        # "prove" that the bug cannot be found.
        unknown = sorted(set(self.bugs) - set(CATALOGUE))
        if unknown:
            raise ValueError(f"unknown bug ids {unknown} (known: {', '.join(CATALOGUE)})")
        object.__setattr__(self, "bugs", frozenset(self.bugs))
