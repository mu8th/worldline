"""The simulated world: processes, their lifecycle, and the run itself.

A :class:`World` owns everything one run needs: the virtual-time event loop,
the network, a disk per process, the random streams and the trace. Code under
test is written as ordinary coroutines that receive a :class:`Context`, the
only handle they have on the outside. Nothing reaches a real clock, socket,
file or random source, so a run is a pure function of its seed and its inputs.

    world = World(seed=7)

    async def echo(ctx):
        while True:
            src, message = await ctx.recv()
            ctx.send(src, message)

    world.add_node(echo)
    world.run(until_us=1_000_000)
    world.trace.fingerprint()   # same value on every run, machine and platform

Processes can be crashed and restarted at any instant. A crash cancels every
task the process owns, discards its memory and whatever it had not synced to
disk; a restart runs its main coroutine again with the surviving disk.
"""

from __future__ import annotations

import asyncio
import traceback
from collections import deque
from collections.abc import Callable, Coroutine
from dataclasses import dataclass, field
from typing import Any

from .disk import Disk, DiskConfig
from .history import History
from .loop import SimLoop
from .network import NetConfig, Network
from .rng import Rng
from .trace import Trace

ProcessMain = Callable[["Context"], Coroutine[Any, Any, None]]

#: Client processes are numbered from here, so a node id never collides.
CLIENT_ID_BASE = 100

NODE = "node"
CLIENT = "client"

#: Timer ranks (see :meth:`SimLoop.call_at_us`). At one instant the faults of
#: the plan act first, then the rest of the environment (a timed restart, say),
#: then the processes.
ENVIRONMENT_RANK = 1
FAULT_RANK = 2


@dataclass(frozen=True)
class Violation:
    """The first thing that went wrong in a run."""

    kind: str  #: stable identifier, e.g. ``"election-safety"`` or ``"linearizability"``
    title: str  #: one line
    detail: str  #: a paragraph, or a traceback for an unexpected exception
    at_us: int
    evidence: dict[str, Any] = field(default_factory=dict)

    def to_json(self) -> dict[str, Any]:
        return {"kind": self.kind, "title": self.title, "detail": self.detail,
                "at_us": self.at_us, "evidence": self.evidence}


class Mailbox:
    """Unbounded single-consumer queue of ``(source, message)`` pairs."""

    __slots__ = ("_items", "_waiter", "_loop")

    def __init__(self, loop: SimLoop) -> None:
        self._items: deque[tuple[int, Any]] = deque()
        self._waiter: asyncio.Future | None = None
        self._loop = loop

    def put(self, item: tuple[int, Any]) -> None:
        self._items.append(item)
        waiter = self._waiter
        if waiter is not None and not waiter.done():
            waiter.set_result(None)

    async def get(self) -> tuple[int, Any]:
        items = self._items
        while not items:
            waiter = self._waiter = self._loop.create_future()
            try:
                await waiter
            finally:
                self._waiter = None
        return items.popleft()

    def __len__(self) -> int:
        return len(self._items)


class Process:
    """One simulated machine. It keeps its disk across crashes and nothing else."""

    __slots__ = ("id", "name", "kind", "main", "disk", "up", "incarnation", "ctx")

    def __init__(self, pid: int, name: str, kind: str, main: ProcessMain, disk: Disk) -> None:
        self.id = pid
        self.name = name
        self.kind = kind
        self.main = main
        self.disk = disk
        self.up = False
        self.incarnation = 0
        self.ctx: Context | None = None

    def __repr__(self) -> str:
        return f"<Process {self.name} {'up' if self.up else 'down'} #{self.incarnation}>"


class Context:
    """Everything one incarnation of a process can see and do.

    A context dies with its incarnation. After a crash its methods do nothing
    (or raise ``CancelledError`` where they would otherwise wait), so cleanup
    code in a cancelled task cannot act on behalf of a dead process.
    """

    def __init__(self, world: World, proc: Process) -> None:
        self._world = world
        self._proc = proc
        self.id = proc.id
        self.name = proc.name
        #: Ids of every node, in order, including this one if it is a node.
        self.nodes: tuple[int, ...] = tuple(
            p.id for p in world.procs.values() if p.kind == NODE
        )
        #: Ids of every other node.
        self.peers: tuple[int, ...] = tuple(pid for pid in self.nodes if pid != proc.id)
        self.incarnation = proc.incarnation
        #: This incarnation's own random stream.
        self.rng: Rng = world.rng.fork(f"proc/{proc.id}/{proc.incarnation}")
        self.disk: Disk = proc.disk
        self.alive = True
        self._inbox = Mailbox(world.loop)
        self._tasks: dict[asyncio.Task, None] = {}  # insertion-ordered: cancel order is fixed

    def __repr__(self) -> str:
        return f"<Context {self.name}#{self.incarnation} {'alive' if self.alive else 'dead'}>"

    # ── Time ──────────────────────────────────────────────────────────────

    def now_us(self) -> int:
        """Current virtual time in microseconds."""
        return self._world.loop._now_us

    async def sleep_us(self, delay_us: int) -> None:
        """Wait ``delay_us`` of virtual time. ``asyncio.sleep`` works too."""
        if not self.alive:
            raise asyncio.CancelledError
        await asyncio.sleep(delay_us / 1_000_000)

    def timer(self, delay_us: int, payload: Any) -> asyncio.TimerHandle:
        """Deliver ``(self.id, payload)`` to this process's own inbox after a delay.

        This lets a process be a plain loop over :meth:`recv` in which timeouts
        are just another kind of message. Cancel the returned handle to disarm
        it; a crash disarms every timer.
        """
        loop = self._world.loop
        return loop.call_at_us(loop._now_us + delay_us, self._fire, payload)

    def _fire(self, payload: Any) -> None:
        if self.alive:
            self._inbox.put((self.id, payload))

    # ── Messages ──────────────────────────────────────────────────────────

    def send(self, dst: int, message: Any) -> None:
        """Send a message. It may be delayed, reordered, duplicated or lost."""
        if self.alive:
            self._world.net.send(self.id, dst, message)

    def broadcast(self, message: Any) -> None:
        """Send a message to every other node."""
        if self.alive:
            send = self._world.net.send
            for pid in self.peers:
                send(self.id, pid, message)

    async def recv(self) -> tuple[int, Any]:
        """Wait for the next ``(source, message)`` pair."""
        if not self.alive:
            raise asyncio.CancelledError
        return await self._inbox.get()

    # ── Concurrency ───────────────────────────────────────────────────────

    def spawn(self, coro: Coroutine[Any, Any, Any], *, name: str | None = None) -> asyncio.Task:
        """Start a task that is cancelled when this process crashes."""
        task = self._world.loop.create_task(coro, name=name)
        self._tasks[task] = None
        task.add_done_callback(self._task_done)
        return task

    def _task_done(self, task: asyncio.Task) -> None:
        self._tasks.pop(task, None)
        if task.cancelled():
            return
        exc = task.exception()
        if exc is not None and self.alive:
            self._world._report_exception(self.name, exc)

    # ── Observability ─────────────────────────────────────────────────────

    def emit(self, kind: str, *fields: Any) -> None:
        """Append an event to the run's trace."""
        if self.alive:
            self._world.emit(kind, *fields)

    def note(self, text: str) -> None:
        """Record a human-readable decision point ("grants vote to n3 in term 4")."""
        if self.alive:
            self._world.emit("note", self.id, text)

    def role(self, role: str, term: int = 0) -> None:
        """Announce this process's role (``"leader"``, ``"follower"``, ...).

        The world remembers the latest role of every process, which is how a
        fault such as "crash the leader" finds its target.
        """
        if self.alive:
            self._world.roles[self.id] = (role, term)
            self._world.emit("role", self.id, role, term)

    def fail(self, kind: str, title: str, detail: str = "", **evidence: Any) -> None:
        """Report that an invariant this process checks on itself does not hold."""
        if self.alive:
            self._world.fail(kind, title, detail, **evidence)

    @property
    def history(self) -> History:
        """The run's client history (for client processes)."""
        return self._world.history


class World:
    """One deterministic run of a distributed system.

    ``seed`` fixes every random choice. ``interleave=True`` additionally makes
    the event loop pick among simultaneously ready callbacks at random (still
    from the seed) instead of in FIFO order.
    """

    def __init__(
        self,
        seed: int,
        *,
        net: NetConfig | None = None,
        disk: DiskConfig | None = None,
        keep_trace: bool = True,
        interleave: bool = False,
        stop_on_violation: bool = True,
    ) -> None:
        self.seed = seed
        self.rng = Rng(seed)
        self.loop = SimLoop(rng=self.rng.fork("scheduler") if interleave else None)
        self.trace = Trace(keep=keep_trace)
        self.procs: dict[int, Process] = {}
        self.roles: dict[int, tuple[str, int]] = {}
        self.net = Network(self, net)
        self.history = History(self)
        self.violation: Violation | None = None
        self.stop_on_violation = stop_on_violation
        self._disk_config = disk or DiskConfig()
        self._observers: list[Callable[[tuple[Any, ...]], None]] = []
        self._started = False
        self._clients = 0

    def __repr__(self) -> str:
        return f"<World seed={self.seed} t={self.now_us}us procs={len(self.procs)}>"

    # ── Building ──────────────────────────────────────────────────────────

    def add_node(self, main: ProcessMain, *, name: str | None = None) -> Process:
        """Add a server process. Nodes are numbered 0, 1, 2, ... in the order added."""
        pid = sum(1 for p in self.procs.values() if p.kind == NODE)
        return self._add(pid, name or f"n{pid + 1}", NODE, main)

    def add_client(self, main: ProcessMain, *, name: str | None = None) -> Process:
        """Add a client process. Clients are numbered from :data:`CLIENT_ID_BASE`."""
        pid = CLIENT_ID_BASE + self._clients
        self._clients += 1
        return self._add(pid, name or f"c{self._clients}", CLIENT, main)

    def _add(self, pid: int, name: str, kind: str, main: ProcessMain) -> Process:
        disk = Disk(self.rng.fork(f"disk/{pid}"), self._disk_config)
        proc = self.procs[pid] = Process(pid, name, kind, main, disk)
        if self._started:
            self._boot(proc)
        return proc

    @property
    def node_ids(self) -> list[int]:
        return [p.id for p in self.procs.values() if p.kind == NODE]

    # ── Running ───────────────────────────────────────────────────────────

    @property
    def now_us(self) -> int:
        return self.loop._now_us

    def run(self, until_us: int | None = None, *, max_steps: int | None = None) -> str:
        """Advance the simulation; see :meth:`SimLoop.run_until` for the result.

        Can be called repeatedly to step through a run. The first call boots
        every process.
        """
        if not self._started:
            self._started = True
            for proc in list(self.procs.values()):
                self._boot(proc)
        reason = self.loop.run_until(until_us, max_steps=max_steps)
        self._collect_loop_errors()
        return reason

    def at(self, when_us: int, callback: Callable[..., Any], *args: Any) -> asyncio.TimerHandle:
        """Call ``callback(*args)`` at an absolute virtual time.

        The environment acts first: a callback scheduled here runs before
        anything a process scheduled for the same instant (and after the
        plan's faults, which :func:`worldline.faults.install_one` puts first).
        """
        return self.loop.call_at_us(when_us, callback, *args, rank=ENVIRONMENT_RANK)

    def after(self, delay_us: int, callback: Callable[..., Any], *args: Any) -> asyncio.TimerHandle:
        """Call ``callback(*args)`` after a delay (see :meth:`at`)."""
        return self.at(self.loop._now_us + delay_us, callback, *args)

    def close(self) -> None:
        """Stop every process and release the loop. The trace stays readable."""
        if self.loop.is_closed():
            return
        for proc in self.procs.values():
            ctx = proc.ctx
            if ctx is not None:
                ctx.alive = False
                for task in list(ctx._tasks):
                    task.cancel()
        # Let the cancelled tasks unwind so none is destroyed while pending.
        self.loop.run_until(self.loop._now_us, max_steps=1_000_000)
        self.loop.close()

    # ── Process lifecycle ─────────────────────────────────────────────────

    def _boot(self, proc: Process) -> None:
        proc.up = True
        ctx = proc.ctx = Context(self, proc)
        task = self.loop.create_task(
            self._supervise(proc, ctx), name=f"{proc.name}#{proc.incarnation}"
        )
        ctx._tasks[task] = None
        task.add_done_callback(lambda done: ctx._tasks.pop(done, None))

    async def _supervise(self, proc: Process, ctx: Context) -> None:
        try:
            await proc.main(ctx)
        except asyncio.CancelledError:
            raise
        except Exception as exc:
            if ctx.alive:
                self._report_exception(proc.name, exc)

    def crash(self, pid: int) -> bool:
        """Kill a process: its tasks, its memory and its unsynced writes are gone."""
        proc = self.procs.get(pid)
        if proc is None or not proc.up:
            return False
        proc.up = False
        ctx = proc.ctx
        if ctx is not None:
            ctx.alive = False
            for task in list(ctx._tasks):
                task.cancel()
        proc.disk.crash()
        self.roles.pop(pid, None)
        self.emit("crash", pid)
        return True

    def restart(self, pid: int) -> bool:
        """Start a crashed process again with whatever its disk still holds."""
        proc = self.procs.get(pid)
        if proc is None or proc.up:
            return False
        proc.incarnation += 1
        self.emit("restart", pid)
        if self._started:
            self._boot(proc)
        else:
            proc.up = True
        return True

    def leader(self) -> int | None:
        """The running process that most recently announced itself leader, if any."""
        best: int | None = None
        best_term = -1
        for pid, (role, term) in self.roles.items():
            if role == "leader" and term > best_term and self.procs[pid].up:
                best, best_term = pid, term
        return best

    def resolve(self, target: int | str) -> int | None:
        """Turn a fault target (a process id or ``"leader"``) into a process id."""
        if isinstance(target, int):
            return target if target in self.procs else None
        if target == "leader":
            return self.leader()
        raise ValueError(f"unknown fault target {target!r}")

    # ── Observability ─────────────────────────────────────────────────────

    def emit(self, kind: str, *fields: Any) -> None:
        """Append ``(now_us, kind, *fields)`` to the trace and notify observers."""
        event = (self.loop._now_us, kind, *fields)
        self.trace.add(event)
        if self._observers:
            for observer in self._observers:
                observer(event)

    def observe(self, callback: Callable[[tuple[Any, ...]], None]) -> None:
        """Call ``callback(event)`` for every trace event from now on (online checkers)."""
        self._observers.append(callback)

    def fail(self, kind: str, title: str, detail: str = "", **evidence: Any) -> None:
        """Record a violation. Only the first one is kept: it is the root of the rest."""
        if self.violation is not None:
            return
        self.violation = Violation(kind, title, detail, self.loop._now_us, dict(evidence))
        self.emit("violation", kind, title)
        if self.stop_on_violation:
            self.loop.stop()

    def _report_exception(self, where: str, exc: BaseException) -> None:
        detail = "".join(traceback.format_exception(type(exc), exc, exc.__traceback__))
        self.fail("exception", f"{where} raised {type(exc).__name__}: {exc}", detail[-4000:])

    def _collect_loop_errors(self) -> None:
        errors = self.loop.errors
        if not errors:
            return
        for context in errors:
            exc = context.get("exception")
            if isinstance(exc, BaseException):
                self._report_exception("a callback", exc)
            else:
                self.fail("exception", str(context.get("message", "event loop error")))
        errors.clear()

    def stats(self) -> dict[str, int]:
        """Cheap counters describing how much work the run did."""
        return {
            "virtual_us": self.loop._now_us,
            "steps": self.loop.steps,
            "events": self.trace.count,
            "messages": self.net.sent,
            "delivered": self.net.delivered,
            "lost": self.net.lost,
        }
