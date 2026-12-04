"""A counter with a lost update: the smallest bug worth finding.

One server keeps an integer and clients add one to it. The obvious client does
it in two round trips, ``write(read() + 1)``. Every message is delivered and
every write is acknowledged, and an increment still goes missing when two
clients overlap:

    c1  read        sees 4
    c2  read        sees 4
    c1  write 5     acknowledged
    c2  write 5     acknowledged: two increments, and the counter moved by one

``counter-lost-update`` runs that client. ``counter-atomic`` runs the fix: a
single ``Increment`` message, so the server reads and writes in one step.

Neither scenario schedules a fault, so the seed decides only timing: on which
ticks of a shared clock each client increments, and how long each message
takes. Two clients on the same tick is all the bug needs, which is why a
failure shrinks to exactly those two increments.

The check at the end of a run: no acknowledged increment is missing, that is,
``counter >= acknowledged``. By then every message has arrived exactly once and
every increment has finished, so a correct server ends with the two equal.
"""

from __future__ import annotations

from collections.abc import Callable, Coroutine
from dataclasses import dataclass
from functools import partial
from typing import Any

from ..faults import FaultProfile
from ..history import OK
from ..network import NetConfig
from ..rng import Rng
from ..scenario import Plan, PlannedOp, Scenario, register
from ..world import Context, World

SERVER = 0  #: the only node

#: Clients act on the ticks of a shared clock. A tick outlasts the slowest
#: increment (four messages of at most 3 ms each), so increments on different
#: ticks never overlap.
TICK_US = 20_000
TICKS = 250


@dataclass(frozen=True)
class Read:
    """Client to server: what is the counter?"""


@dataclass(frozen=True)
class Write:
    """Client to server: set the counter to ``value``."""

    value: int


@dataclass(frozen=True)
class Increment:
    """Client to server: add one."""


@dataclass(frozen=True)
class Reply:
    """Server to client: the counter once the request has been applied."""

    value: int


class Server:
    """The whole service: one integer, changed by whichever message arrives next."""

    def __init__(self) -> None:
        self.counter = 0

    async def run(self, ctx: Context) -> None:
        while True:
            src, message = await ctx.recv()
            if isinstance(message, Write):
                self.counter = message.value
            elif isinstance(message, Increment):
                self.counter += 1
            ctx.send(src, Reply(self.counter))


async def read_then_write(ctx: Context) -> int:
    """Add one in two round trips. Another client's write can land between them."""
    ctx.send(SERVER, Read())
    _, reply = await ctx.recv()
    ctx.note(f"read {reply.value}, will write {reply.value + 1}")
    ctx.send(SERVER, Write(reply.value + 1))
    _, reply = await ctx.recv()
    return reply.value


async def increment_on_server(ctx: Context) -> int:
    """Add one in one round trip: there is no gap for another client to fall into."""
    ctx.send(SERVER, Increment())
    _, reply = await ctx.recv()
    return reply.value


#: How a client adds one: either of the two functions above.
Incrementer = Callable[[Context], Coroutine[Any, Any, int]]


async def client(ctx: Context, ops: list[PlannedOp], increment: Incrementer) -> None:
    """Run this client's planned increments in order, none before its time."""
    for at_us, _, kind, key, arg in ops:
        if at_us > ctx.now_us():
            await ctx.sleep_us(at_us - ctx.now_us())
        op = ctx.history.invoke(ctx.id, kind, key, arg)
        ctx.history.ok(op, await increment(ctx))


def acknowledged(world: World) -> int:
    """How many increments a client saw acknowledged."""
    return sum(1 for op in world.history.ops if op.outcome == OK)


class Counter(Scenario):
    """What both scenarios share: one server, three clients, no faults."""

    nodes = 1
    clients = 3
    #: Increments per client.
    increments = 3
    duration_us = TICKS * TICK_US
    profile = FaultProfile()
    #: Delays are jittery, yet a write never arrives before a read sent on the
    #: same tick (three messages of at least 1 ms against one of at most 3 ms).
    #: Two read-then-write clients on one tick therefore always interleave.
    net = NetConfig(latency_us=(1_000, 3_000))
    #: The only difference between the two scenarios.
    increment: Incrementer

    def workload(self, rng: Rng) -> list[PlannedOp]:
        """Each client increments on a few distinct ticks, picked by the seed."""
        return [
            (tick * TICK_US, index, "incr", "counter", None)
            for index in range(self.clients)
            for tick in rng.sample(range(TICKS), self.increments)
        ]

    def build(self, world: World, plan: Plan) -> Server:
        server = Server()
        world.add_node(server.run)
        for index in range(self.clients):
            ops = [op for op in plan.ops if op[1] == index]
            world.add_client(partial(client, ops=ops, increment=self.increment))
        return server

    def check(self, world: World, server: Server) -> None:
        acked = acknowledged(world)
        if server.counter < acked:
            world.fail(
                "lost-update",
                f"counter is {server.counter} after {acked} acknowledged increments",
                "Every one of those increments was acknowledged, yet the counter is "
                f"{acked - server.counter} behind: clients read the same value and each "
                "wrote back that value plus one.",
                counter=server.counter,
                acked=acked,
            )

    def summarize(self, world: World, server: Server) -> dict[str, Any]:
        return {"counter": server.counter, "acked": acknowledged(world)}


class LostUpdate(Counter):
    name = "counter-lost-update"
    title = "Counter: read, then write"
    description = (
        "Three clients increment a counter on one server by reading it and writing back "
        "one more. Nothing crashes and no message is lost, but two clients that start on "
        "the same tick both read the same value, and one of their increments disappears. "
        "Checked at the end: the counter is not behind the acknowledged increments."
    )
    increment = staticmethod(read_then_write)


class Atomic(Counter):
    name = "counter-atomic"
    title = "Counter: atomic increment"
    description = (
        "The same clients on the same ticks as counter-lost-update, but an increment is "
        "one message and the server adds one itself. The check holds for every seed."
    )
    increment = staticmethod(increment_on_server)


LOST_UPDATE = register(LostUpdate())
ATOMIC = register(Atomic())
