"""What clients saw: the input to the linearizability checker.

A :class:`History` records every client operation twice, when it is invoked
and when it completes, with virtual timestamps. An operation ends one of three
ways:

``ok``
    The client got a reply. The operation took effect, with this result.
``fail``
    The operation definitely did not take effect.
``info``
    The client gave up waiting. The operation may have taken effect, may still
    take effect later, or may never. A checker must allow all three; treating
    a timeout as a failure is the classic way to "prove" a correct system
    wrong, and treating it as success is how real bugs get waved through.

Keys, arguments and results should be ints, strings, ``None`` or tuples of
those, so they survive a trip through the trace and through JSON.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from .world import World

OK = "ok"
FAIL = "fail"
INFO = "info"


@dataclass(slots=True)
class Op:
    """One client operation."""

    id: int
    client: int
    kind: str
    key: Any
    arg: Any
    invoke_us: int
    complete_us: int | None = None
    outcome: str = INFO
    result: Any = None

    def to_json(self) -> list[Any]:
        arg = list(self.arg) if isinstance(self.arg, tuple) else self.arg
        return [self.id, self.client, self.kind, self.key, arg, self.invoke_us,
                -1 if self.complete_us is None else self.complete_us, self.outcome, self.result]


class History:
    """Every client operation of one run, in invocation order."""

    def __init__(self, world: World) -> None:
        self._world = world
        self.ops: list[Op] = []

    def __len__(self) -> int:
        return len(self.ops)

    def invoke(self, client: int, kind: str, key: Any, arg: Any = None) -> Op:
        """Record that ``client`` started an operation. Call just before sending it."""
        world = self._world
        op = Op(len(self.ops), client, kind, key, arg, world.loop._now_us)
        self.ops.append(op)
        world.emit("invoke", op.id, client, kind, key, arg)
        return op

    def complete(self, op: Op, outcome: str, result: Any = None) -> None:
        """Record how an operation ended. Only the first completion counts."""
        if op.complete_us is not None:
            return
        world = self._world
        op.complete_us = world.loop._now_us
        op.outcome = outcome
        op.result = result
        world.emit("complete", op.id, outcome, result)

    def ok(self, op: Op, result: Any = None) -> None:
        self.complete(op, OK, result)

    def fail(self, op: Op) -> None:
        self.complete(op, FAIL)

    def info(self, op: Op) -> None:
        self.complete(op, INFO)
