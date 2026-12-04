"""The replicated state machine: a key-value store with exactly-once commands.

Raft's job is to give every node the same sequence of commands. This is the
thing the commands are applied to: a dictionary, deterministic by construction,
so nodes that apply the same log reach the same state.

Three commands:

``put(key, value)``
    Set the key. Returns ``None``.
``get(key)``
    Returns the value, or ``None`` if the key was never set. A read is a
    command like any other and goes through the log; that is what makes it
    linearizable.
``cas(key, (expected, new))``
    Set the key to ``new`` if it currently holds ``expected``. Returns whether
    it did. ``expected`` may be ``None``, meaning "not set yet".

Exactly-once (section 8 of the Raft paper): a client that gets no reply sends
its command again, and both copies may be committed. The store keeps, for every
client, the serial number of the last command it applied and the result, and
answers a repeat from that table instead of running it a second time. A client
has one command outstanding at a time, so one remembered result per client is
enough.
"""

from __future__ import annotations

from typing import Any

from .bugs import NO_DEDUP
from .messages import ClientRequest

PUT = "put"
GET = "get"
CAS = "cas"


class KvStore:
    """One node's copy of the state machine. It lives in memory and is rebuilt
    from the log after a restart."""

    def __init__(self, bugs: frozenset[str] = frozenset()) -> None:
        self._bugs = bugs
        self._data: dict[str, Any] = {}
        #: client id -> (serial number of its last applied command, the result).
        self._sessions: dict[int, tuple[int, Any]] = {}

    def apply(self, command: ClientRequest) -> Any:
        """Apply one committed command and return its result."""
        last_seq, last_result = self._sessions.get(command.client_id, (0, None))
        repeat = command.seq <= last_seq
        if NO_DEDUP in self._bugs:
            # BUG no-dedup: breaks the exactly-once rule of section 8. A command
            # that was committed twice, because its client retried it, runs twice.
            repeat = False
        if repeat:
            # A copy older than the last one applied has no one waiting for it:
            # the client only moves on once it stops asking.
            return last_result if command.seq == last_seq else None
        result = self._execute(command)
        self._sessions[command.client_id] = (command.seq, result)
        return result

    def read(self, key: str) -> Any:
        """The value of ``key`` in this copy of the state, or ``None``."""
        return self._data.get(key)

    def _execute(self, command: ClientRequest) -> Any:
        kind, key = command.kind, command.key
        if kind == GET:
            return self._data.get(key)
        if kind == PUT:
            self._data[key] = command.arg
            return None
        if kind == CAS:
            expected, new = command.arg
            if self._data.get(key) != expected:
                return False
            self._data[key] = new
            return True
        raise ValueError(f"unknown command kind {kind!r}")
