"""A deterministic asyncio event loop with a virtual clock.

:class:`SimLoop` implements the part of :class:`asyncio.AbstractEventLoop` that
coroutines, tasks, futures, timeouts, queues and locks are built on, and
nothing that touches the outside world. Time is a counter of microseconds: it
only moves when every runnable callback has run, and then it jumps straight to
the next timer. A simulated minute of an idle cluster costs nothing, and a run
with the same inputs executes the same callbacks in the same order every time.

Unmodified asyncio code works on it::

    async def main():
        await asyncio.sleep(3600)        # returns immediately, one hour later
        return asyncio.get_running_loop().time()

    SimLoop().run_until_complete(main())  # 3600.0

Sockets, subprocesses, executors and signals are left unimplemented on purpose
(they raise ``NotImplementedError``): code under simulation reaches the network
and disk through :class:`worldline.world.Context`, never the operating system.
"""

from __future__ import annotations

import asyncio
import collections
import heapq
from asyncio import events, tasks
from collections.abc import Callable
from typing import Any

from .rng import Rng

MICROS = 1_000_000

#: Subtracted from a timer's sequence number once per rank, so that at one
#: instant every timer of a higher rank sorts before every timer of a lower one.
_RANK_STEP = 1 << 62

#: Reasons :meth:`SimLoop.run_until` can return.
IDLE = "idle"  # nothing left to run and no timer pending
DEADLINE = "deadline"  # virtual time reached the requested instant
STOPPED = "stopped"  # stop() was called
STEPS = "steps"  # the step budget ran out (a livelock guard)


class SimTask(asyncio.Task):
    """A task whose hash is its creation order instead of its memory address.

    asyncio keeps tasks in sets (``TaskGroup``, ``asyncio.wait``, the common
    "background tasks" pattern), and a set iterates in hash order. The default
    hash of an object is derived from its address, which changes from run to
    run, so code as innocent as a ``TaskGroup`` cancelling its children would
    do so in a different order each time. Numbering tasks removes that last
    source of accidental nondeterminism.
    """

    def __init__(self, coro, *, loop: SimLoop, **kwargs) -> None:
        loop._task_seq += 1
        self._sim_hash = loop._task_seq  # set first: asyncio hashes the task in __init__
        super().__init__(coro, loop=loop, **kwargs)

    def __hash__(self) -> int:
        return self._sim_hash


class SimLoop(asyncio.AbstractEventLoop):
    """Single-threaded, deterministic event loop driven by a virtual clock.

    Callbacks scheduled for the same instant run in the order they were
    scheduled, exactly as asyncio promises. Pass ``rng`` to make the loop pick
    the next ready callback at random instead: a seeded way to explore task
    interleavings that FIFO order would never produce.
    """

    def __init__(self, *, rng: Rng | None = None) -> None:
        self._now_us = 0
        self._ready: collections.deque[asyncio.Handle] = collections.deque()
        self._timers: list[tuple[int, int, asyncio.TimerHandle]] = []
        self._seq = 0
        self._task_seq = 0
        self._cancelled_timers = 0
        self._rng = rng
        self._running = False
        self._stopping = False
        self._closed = False
        self._exception_handler: Callable[[SimLoop, dict[str, Any]], object] | None = None
        #: Callbacks executed so far.
        self.steps = 0
        #: Contexts passed to the default exception handler (unhandled errors).
        self.errors: list[dict[str, Any]] = []

    def __repr__(self) -> str:
        state = "closed" if self._closed else "running" if self._running else "idle"
        return f"<SimLoop {state} t={self._now_us}us steps={self.steps}>"

    # ── Clock ─────────────────────────────────────────────────────────────

    def time(self) -> float:
        """Virtual time in seconds (what ``loop.time()`` callers expect)."""
        return self._now_us / MICROS

    @property
    def now_us(self) -> int:
        """Virtual time in integer microseconds (what the simulator uses)."""
        return self._now_us

    # ── Scheduling ────────────────────────────────────────────────────────

    def call_soon(self, callback, *args, context=None) -> asyncio.Handle:
        self._check_closed()
        handle = events.Handle(callback, args, self, context)
        self._ready.append(handle)
        return handle

    # There is one thread, so the thread-safe variant is the same operation.
    call_soon_threadsafe = call_soon

    def call_later(self, delay, callback, *args, context=None) -> asyncio.TimerHandle:
        when_us = self._now_us + max(0, round(delay * MICROS))
        return self._schedule(when_us, callback, args, context)

    def call_at(self, when, callback, *args, context=None) -> asyncio.TimerHandle:
        return self._schedule(max(self._now_us, round(when * MICROS)), callback, args, context)

    def call_at_us(self, when_us: int, callback, *args, rank: int = 0):
        """Schedule at an absolute virtual time given in integer microseconds.

        Timers due at the same instant fire highest ``rank`` first, however
        late they were requested, and in the order requested within a rank.
        Ordinary timers have rank 0. The world gives faults the highest rank:
        a fault injected halfway through a run then lands in exactly the place
        it would have had if it had been in the plan from the start, so the two
        runs stay identical.
        """
        return self._schedule(max(self._now_us, when_us), callback, args, None, rank)

    def _schedule(self, when_us: int, callback, args, context, rank: int = 0):
        self._check_closed()
        handle = events.TimerHandle(when_us / MICROS, callback, args, self, context)
        handle._scheduled = True
        # The sequence number breaks ties, so equal deadlines fire in the order
        # they were requested and heapq never has to compare two handles.
        self._seq += 1
        order = self._seq - rank * _RANK_STEP
        heapq.heappush(self._timers, (when_us, order, handle))
        return handle

    def _timer_handle_cancelled(self, handle: asyncio.TimerHandle) -> None:
        # Cancelled timers are skipped when they reach the top of the heap. A
        # workload that resets a timeout on every message would otherwise grow
        # the heap without bound, so compact once most of it is dead weight.
        if not handle._scheduled:
            return
        self._cancelled_timers += 1
        if self._cancelled_timers > 512 and self._cancelled_timers * 2 > len(self._timers):
            # Rebuild in place: the run loop holds a reference to this list.
            self._timers[:] = [entry for entry in self._timers if not entry[2]._cancelled]
            heapq.heapify(self._timers)
            self._cancelled_timers = 0

    # ── Futures and tasks ─────────────────────────────────────────────────

    def create_future(self) -> asyncio.Future:
        return asyncio.Future(loop=self)

    def create_task(self, coro, *, name=None, context=None, **kwargs) -> asyncio.Task:
        self._check_closed()
        if context is not None:
            kwargs["context"] = context
        return SimTask(coro, loop=self, name=name, **kwargs)

    # ── Running ───────────────────────────────────────────────────────────

    def run_until(self, when_us: int | None = None, *, max_steps: int | None = None) -> str:
        """Run until virtual time ``when_us``, or until nothing is left to do.

        Every callback due at or before ``when_us`` runs, including callbacks
        those schedule for the same instant; the clock is then left at exactly
        ``when_us``. Returns :data:`DEADLINE`, :data:`IDLE`, :data:`STOPPED` or
        :data:`STEPS`.
        """
        self._check_closed()
        if self._running:
            raise RuntimeError("this SimLoop is already running")
        # A simulation may be started from inside a real event loop (a web
        # handler, a notebook). Remember that loop and restore it afterwards;
        # it is simply paused while the simulation runs to completion. So is
        # the task that made the call: since Python 3.14 asyncio allows one
        # running task per thread, not one per loop, and would refuse to step
        # any task of the simulation while that one still counts as running.
        outer = events._get_running_loop()
        outer_task = tasks.current_task(outer) if outer is not None else None
        if outer_task is not None:
            tasks._leave_task(outer, outer_task)
        events._set_running_loop(self)
        self._running = True
        self._stopping = False
        ready = self._ready
        timers = self._timers
        rng = self._rng
        budget = max_steps
        try:
            while True:
                if self._stopping:
                    return STOPPED
                if not ready:
                    while timers and timers[0][2]._cancelled:
                        heapq.heappop(timers)
                        self._cancelled_timers = max(0, self._cancelled_timers - 1)
                    if not timers:
                        if when_us is not None and when_us > self._now_us:
                            self._now_us = when_us
                        return IDLE
                    due_us = timers[0][0]
                    if when_us is not None and due_us > when_us:
                        if when_us > self._now_us:
                            self._now_us = when_us
                        return DEADLINE
                    if due_us > self._now_us:
                        self._now_us = due_us
                    while timers and timers[0][0] <= self._now_us:
                        handle = heapq.heappop(timers)[2]
                        handle._scheduled = False
                        if handle._cancelled:
                            self._cancelled_timers = max(0, self._cancelled_timers - 1)
                        else:
                            ready.append(handle)
                    continue
                if budget is not None:
                    if budget <= 0:
                        return STEPS
                    budget -= 1
                if rng is not None and len(ready) > 1:
                    ready.rotate(-int(rng.random() * len(ready)))
                handle = ready.popleft()
                if handle._cancelled:
                    continue
                self.steps += 1
                handle._run()
        finally:
            self._running = False
            events._set_running_loop(outer)
            if outer_task is not None:
                tasks._enter_task(outer, outer_task)

    def run_forever(self) -> None:
        self.run_until(None)

    def run_until_complete(self, future):
        """Run until ``future`` (a coroutine or future) is done; return its result."""
        self._check_closed()
        future = asyncio.ensure_future(future, loop=self)
        future.add_done_callback(self._stop_when_done)
        try:
            self.run_until(None)
        finally:
            future.remove_done_callback(self._stop_when_done)
        if not future.done():
            raise RuntimeError(
                "the loop went idle before the awaited future finished: "
                "every task is waiting on something that can no longer happen"
            )
        return future.result()

    def _stop_when_done(self, _future) -> None:
        self._stopping = True

    def stop(self) -> None:
        """Make the current :meth:`run_until` return after the running callback."""
        self._stopping = True

    def is_running(self) -> bool:
        return self._running

    def is_closed(self) -> bool:
        return self._closed

    def close(self) -> None:
        if self._running:
            raise RuntimeError("cannot close a running loop")
        self._closed = True
        self._ready.clear()
        self._timers.clear()

    def _check_closed(self) -> None:
        if self._closed:
            raise RuntimeError("SimLoop is closed")

    async def shutdown_asyncgens(self) -> None:
        return None

    async def shutdown_default_executor(self, timeout=None) -> None:
        return None

    # ── Debug flag and error reporting (asyncio internals ask for these) ──

    def get_debug(self) -> bool:
        return False

    def set_debug(self, enabled: bool) -> None:
        return None

    def get_exception_handler(self):
        return self._exception_handler

    def set_exception_handler(self, handler) -> None:
        self._exception_handler = handler

    def default_exception_handler(self, context: dict[str, Any]) -> None:
        """Keep the error for the simulation to report; never print or exit."""
        self.errors.append(context)

    def call_exception_handler(self, context: dict[str, Any]) -> None:
        if self._exception_handler is None:
            self.default_exception_handler(context)
            return
        try:
            self._exception_handler(self, context)
        except (SystemExit, KeyboardInterrupt):
            raise
        except BaseException as exc:
            self.errors.append(
                {"message": "the exception handler itself raised", "exception": exc,
                 "context": context}
            )
