"""The record of one run, and its fingerprint.

Everything observable in a simulation is appended to the :class:`Trace` as a
flat tuple ``(time_us, kind, *fields)`` whose fields are integers, strings,
``None`` or nested lists and tuples of those. The trace has two jobs:

* it is what a person or a visualizer reads to understand a run, and
* its SHA-256 is the run's fingerprint. Two executions with the same
  fingerprint took the same steps in the same order, so comparing fingerprints
  is how determinism is tested: the same seed must produce the same hash in a
  second process, on another machine and in a browser.

Event kinds the kernel emits itself (``t`` is the leading timestamp):

=============  ==========================================================
``msg``        ``(t, "msg", id, src, dst, label, tag, arrive_us, fate)``
               A message was sent. ``fate`` is :data:`SENT`, or the reason it
               was never put on the wire (:data:`DROPPED`, :data:`CUT`).
``lost``       ``(t, "lost", id, reason)`` A message in flight did not arrive
               (:data:`CUT` or :data:`DEAD`). Arrivals are not logged: a
               ``msg`` with no later ``lost`` arrived at ``arrive_us``.
``crash``      ``(t, "crash", pid)``
``restart``    ``(t, "restart", pid)``
``partition``  ``(t, "partition", [[pid, ...], ...])``
``heal``       ``(t, "heal")``
``cut``        ``(t, "cut", a, b)`` and ``mend`` for single links
``netcfg``     ``(t, "netcfg", drop_ppm, latency_lo_us, latency_hi_us)``
``role``       ``(t, "role", pid, role, term)`` (emitted by leader-based systems)
``note``       ``(t, "note", pid, text)`` A human-readable decision point.
``invoke``     ``(t, "invoke", op_id, client, kind, key, arg)``
``complete``   ``(t, "complete", op_id, outcome, result)``
``violation``  ``(t, "violation", kind, title)``
=============  ==========================================================

Systems under test add their own kinds through ``Context.emit``.
"""

from __future__ import annotations

import hashlib
from typing import Any

# Message fates (the ``fate`` and ``reason`` fields above).
SENT = 0  # put on the wire
DROPPED = 1  # random loss
CUT = 2  # the link between the two endpoints was partitioned
DEAD = 3  # the destination process was down on arrival

Event = tuple[Any, ...]


class Trace:
    """Append-only event log with an incremental fingerprint."""

    __slots__ = ("events", "count", "_keep", "_hash")

    def __init__(self, keep: bool = True) -> None:
        #: The events, when ``keep`` is true. Exploration runs thousands of
        #: seeds and only needs fingerprints, so it turns storage off.
        self.events: list[Event] = []
        self.count = 0
        self._keep = keep
        self._hash = hashlib.sha256()

    def add(self, event: Event) -> None:
        self.count += 1
        # repr() of ints, strings, None and nested lists/tuples of them is
        # stable across CPython versions and platforms, and it is much cheaper
        # than a JSON encode on this hot path.
        self._hash.update(repr(event).encode())
        if self._keep:
            self.events.append(event)

    def fingerprint(self) -> str:
        """Hex SHA-256 of everything recorded so far."""
        return self._hash.hexdigest()
