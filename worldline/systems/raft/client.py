"""A client of the key-value store, and the record it keeps of what it saw.

A client runs a planned list of operations in order, one at a time. For each
one it sends a :class:`~worldline.systems.raft.messages.ClientRequest` to the
node it believes is leader and waits. Three things can come back:

* a reply with ``ok``: the command was applied, and this is its result;
* a redirect: that node is not the leader and names the one it believes is;
* nothing, before the per-attempt timeout runs out.

After a redirect or a timeout the client asks another node, with the same
serial number, so the state machine can tell a retry from a new command. It
keeps trying until the operation's deadline and then gives up.

Every operation is written to the run's :class:`~worldline.history.History`,
which is what a linearizability checker later reads. The outcome is ``ok`` or
``info``, never ``fail``: a client that hears nothing cannot know that its
command was not applied. The request may have been committed and only the
reply lost, or it may still be sitting in some leader's log.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

from worldline.history import Op
from worldline.scenario import PlannedOp
from worldline.world import Context, ProcessMain

from .config import RaftConfig
from .messages import ClientReply, ClientRequest


@dataclass(frozen=True, slots=True)
class AttemptTimeout:
    """Timer payload: attempt number ``attempt`` got no reply in time."""

    attempt: int


def kv_client(ops: Sequence[PlannedOp], config: RaftConfig) -> ProcessMain:
    """A process main, for ``World.add_client``, that runs ``ops``.

    ``ops`` are this client's own operations, ``(at_us, client_index, kind,
    key, arg)`` in order. Each starts when the one before it has ended, and
    never before its ``at_us``.
    """
    planned = tuple(ops)

    async def main(ctx: Context) -> None:
        client = _Client(ctx, config)
        for at_us, _client_index, kind, key, arg in planned:
            wait_us = at_us - ctx.now_us()
            if wait_us > 0:
                await ctx.sleep_us(wait_us)
            await client.execute(kind, key, arg)

    return main


class _Client:
    def __init__(self, ctx: Context, config: RaftConfig) -> None:
        self._ctx = ctx
        self._config = config
        #: The node that last answered as leader, until it stops answering.
        self._leader: int | None = None
        self._seq = 0
        #: Counts attempts across all operations, so that every attempt timer
        #: is distinct and a late one is recognised.
        self._attempts = 0

    async def execute(self, kind: str, key: str, arg: Any) -> None:
        """Run one operation to its end and record how it ended."""
        ctx = self._ctx
        self._seq += 1
        request = ClientRequest(ctx.id, self._seq, kind, key, arg)
        op: Op = ctx.history.invoke(ctx.id, kind, key, arg)
        deadline_us = ctx.now_us() + self._config.client_deadline_us
        target = self._leader
        while ctx.now_us() < deadline_us:
            if target is None:
                target = ctx.rng.choice(ctx.nodes)
            answer = await self._attempt(target, request, deadline_us)
            if answer is None:
                self._leader = None
            else:
                src, reply = answer
                if reply.ok:
                    self._leader = src
                    ctx.history.ok(op, reply.result)
                    return
                self._leader = reply.leader_hint
            target = self._leader if self._leader is not None else self._another(target)
        ctx.history.info(op)

    async def _attempt(
        self, target: int, request: ClientRequest, deadline_us: int
    ) -> tuple[int, ClientReply] | None:
        """Send the request to ``target``; return its answer, or ``None`` on a timeout."""
        ctx = self._ctx
        ctx.send(target, request)
        self._attempts += 1
        wait_us = min(self._config.client_attempt_us, deadline_us - ctx.now_us())
        timer = ctx.timer(wait_us, AttemptTimeout(self._attempts))
        while True:
            src, message = await ctx.recv()
            if isinstance(message, AttemptTimeout):
                if message.attempt == self._attempts:
                    return None
            elif message.seq == request.seq and (message.ok or src == target):
                # A result counts whoever sends it, even a node this client
                # gave up on. A redirect counts only from the node just asked:
                # an old one says nothing about the attempt in progress.
                timer.cancel()
                return src, message

    def _another(self, tried: int) -> int:
        """A node other than ``tried``, if there is one."""
        others = [pid for pid in self._ctx.nodes if pid != tried]
        return self._ctx.rng.choice(others) if others else tried
