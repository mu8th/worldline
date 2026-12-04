"""Simulated tests under pytest: an async test run once per seed, on virtual time.

Decorate an ``async def`` test whose first parameter is a
:class:`~worldline.world.World`. The decorator turns it into a plain function
that pytest calls like any other test (further parameters are fixtures, as
usual). Each seed gets a fresh world, and the test's coroutine runs on that
world's event loop: it can add processes and wait for them, or just await
asyncio code, and every sleep and timeout takes virtual time.

>>> import asyncio
>>> from worldline.testing import simulate
>>> @simulate(seeds=20)
... async def test_echo_replies_in_order(world):
...     async def echo(ctx):
...         while True:
...             sender, message = await ctx.recv()
...             ctx.send(sender, message)
...     replies = []
...     async def client(ctx):
...         for n in range(3):
...             ctx.send(0, n)
...         for _ in range(3):
...             replies.append((await ctx.recv())[1])
...     world.add_node(echo)
...     world.add_client(client)
...     await asyncio.sleep(1)
...     assert replies == [0, 1, 2], f"replies came back as {replies}"
>>> test_echo_replies_in_order()
Traceback (most recent call last):
  ...
AssertionError: seed 0 failed: AssertionError: replies came back as [0, 2, 1]
Set WORLDLINE_SEED=0 to run only that seed.

The network delays each message by its own random amount, so replies can
overtake each other, and seed 0 is a run in which they do. With
``WORLDLINE_SEED=0`` set, only that seed runs, and it fails the same way every
time. A test that assumes no order, ``assert sorted(replies) == [0, 1, 2]``,
passes for all twenty seeds.
"""

from __future__ import annotations

import asyncio
import functools
import inspect
import os
from collections.abc import Callable, Coroutine
from typing import Any

from .loop import DEADLINE, IDLE, STEPS
from .world import World

#: Set it to a seed to run that seed alone.
SEED_VARIABLE = "WORLDLINE_SEED"

#: Callbacks one seed may run. More, and the test is reported as spinning.
MAX_STEPS = 2_000_000

AsyncTest = Callable[..., Coroutine[Any, Any, None]]


def simulate(
    seeds: int = 100, *, timeout_us: int = 600_000_000, interleave: bool = False
) -> Callable[[AsyncTest], Callable[..., None]]:
    """Run the decorated test once per seed, from 0 to ``seeds - 1``, stopping at a failure.

    A seed fails when the test or a process raises, when something reports a
    violation through ``world.fail``, and when the test cannot finish: it is
    waiting with nothing left to happen, or runs past ``timeout_us``.
    ``interleave=True`` lets the seed reorder callbacks that are ready at the
    same instant too (see :class:`~worldline.world.World`); without it, a test
    whose only randomness is task scheduling runs the same way for every seed.
    """
    if seeds < 1:
        raise ValueError("seeds must be at least 1")

    def decorate(test: AsyncTest) -> Callable[..., None]:
        @functools.wraps(test)
        def run_seeds(*args: Any, **kwargs: Any) -> None:
            for seed in _seeds(seeds):
                world = World(seed, interleave=interleave)
                failure, cause = _run(world, test(world, *args, **kwargs), timeout_us)
                if failure is not None:
                    raise AssertionError(
                        f"seed {seed} failed: {failure}\n"
                        f"Set {SEED_VARIABLE}={seed} to run only that seed."
                    ) from cause

        # pytest reads a test's parameters as fixtures to supply; the world is not one.
        signature = inspect.signature(test)
        parameters = list(signature.parameters.values())[1:]
        run_seeds.__signature__ = signature.replace(parameters=parameters)
        return run_seeds

    return decorate


def _seeds(count: int) -> range:
    chosen = os.environ.get(SEED_VARIABLE, "").strip()
    if not chosen:
        return range(count)
    if not chosen.isdecimal():
        raise ValueError(f"{SEED_VARIABLE} must be a whole number, not {chosen!r}")
    return range(int(chosen), int(chosen) + 1)


def _run(
    world: World, test: Coroutine[Any, Any, None], timeout_us: int
) -> tuple[str | None, BaseException | None]:
    """Run one seed's test to its end. Returns what went wrong, if anything, and why."""
    task = world.loop.create_task(test)
    task.add_done_callback(_stop_loop)
    try:
        reason = world.run(until_us=timeout_us, max_steps=MAX_STEPS)
        violation = world.violation
        if violation is not None:
            return f"{violation.kind}: {violation.title}\n{violation.detail}".rstrip(), None
        if task.cancelled():
            return "the test was cancelled", None
        if task.done():
            error = task.exception()
            return (None, None) if error is None else (f"{type(error).__name__}: {error}", error)
        return _UNFINISHED[reason].format(timeout_us=timeout_us, steps=MAX_STEPS), None
    finally:
        # Closing the world lets cancelled tasks unwind, which must not stop it halfway.
        task.remove_done_callback(_stop_loop)
        task.cancel()
        world.close()


def _stop_loop(task: asyncio.Task) -> None:
    task.get_loop().stop()


#: Why a test that never finished stopped, by what :meth:`World.run` returned.
_UNFINISHED = {
    IDLE: "the test was still waiting when nothing was left to happen",
    DEADLINE: "the test was still running after {timeout_us:,} us of virtual time",
    STEPS: "the test was still busy after {steps:,} callbacks without finishing",
}
