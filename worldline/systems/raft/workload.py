"""A mixed workload for the key-value store, drawn from a seed.

The workload is planned before the run starts, as plain data: a list of
``(at_us, client_index, kind, key, arg)`` in the format of
:data:`worldline.scenario.PlannedOp`. Planning ahead is what lets a failing run
be replayed, and its operations removed one by one while shrinking.

Two choices make the resulting history easy to judge:

* Every write stores a value no other operation writes, so a read shows
  exactly which write it saw.
* A ``cas`` expects the value that was planned to be written last to its key.
  In a quiet run it usually succeeds; when operations overtake each other, or
  an earlier write is lost, it fails. A history gets both outcomes.
"""

from __future__ import annotations

from collections.abc import Sequence

from worldline.rng import Rng
from worldline.scenario import PlannedOp

from .kv import CAS, GET, PUT


def mixed_workload(
    rng: Rng,
    *,
    clients: int,
    count: int,
    until_us: int,
    keys: Sequence[str] = ("x", "y", "z"),
) -> list[PlannedOp]:
    """Plan ``count`` operations for ``clients`` clients: 40% get, 40% put, 20% cas.

    Start times are uniform between 0 and ``until_us``. A scenario ends the
    window early enough for the last operations to finish before the run
    does. The result is in time order.
    """
    start_times = sorted(rng.randint(0, until_us) for _ in range(count))
    planned_value: dict[str, int] = {}
    ops: list[PlannedOp] = []
    for value, at_us in enumerate(start_times, start=1):
        client = rng.randint(0, clients - 1)
        key = rng.choice(keys)
        roll = rng.random()
        if roll < 0.4:
            ops.append((at_us, client, GET, key, None))
            continue
        if roll < 0.8:
            ops.append((at_us, client, PUT, key, value))
        else:
            ops.append((at_us, client, CAS, key, (planned_value.get(key), value)))
        planned_value[key] = value
    return ops
