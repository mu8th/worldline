"""Exploring: run one scenario over many seeds and keep what each run showed.

A seed is one complete execution. Finding a bug is a matter of running seeds
until one of them breaks something the scenario checks, so the explorer is a
loop: run a seed, keep a small summary, stop when asked to. A run is a pure
function of its seed, which is why the summary is enough. The seed brings the
whole run back, trace included, whenever someone wants to look at it.

    found = explore(scenario, range(10_000))
    found.first_failure.seed      # replay it, or hand it to shrink()

Seeds do not depend on each other, so they can be spread over worker
processes. That changes how long the answer takes and nothing else: summaries
are reported in seed order, and stopping after the N-th failure keeps exactly
the seeds up to that one, whatever the number of workers.

A worker process is not handed the scenario object. Pickling one breaks as
soon as it holds a closure or a lambda, and the worker would have to import
the scenario's module to rebuild it anyway. It is given two strings instead,
the module that defines the scenario and the scenario's name, and finds the
scenario in the registry after importing the module. When that cannot work
(the scenario is not the one registered under its name, or the platform has
no processes, as in a browser) the run stays in this process and says so.
"""

from __future__ import annotations

import importlib
import time
from collections import deque
from collections.abc import Callable, Iterable, Iterator
from concurrent.futures import BrokenExecutor, Executor, Future
from dataclasses import dataclass, field
from itertools import islice
from typing import Any

from .scenario import RunResult, Scenario
from .scenario import get as registered

#: Seeds go to a worker in batches, because the round trip to a worker costs a
#: fraction of a millisecond: as much as a small run. A batch is sized to take
#: about this long, which makes the round trip negligible and still lets the
#: exploration stop (the N-th failure, the time budget) without a long wait.
_BATCH_MS = 20.0
_BATCH_MAX = 64

#: Batches in flight per worker: one running and one waiting, so that a worker
#: never idles while this process is busy reading results.
_AHEAD = 2


@dataclass(frozen=True)
class RunSummary:
    """What is kept for every explored seed: small, and enough to find the run again."""

    seed: int
    ok: bool
    kind: str | None  #: violation kind, if the run failed
    title: str | None  #: violation title, if the run failed
    fingerprint: str  #: hex SHA-256 of the trace
    stats: dict[str, int]
    summary: dict[str, Any]
    #: Wall time of this run. Not compared: two summaries are equal when the
    #: runs were, however long each one took.
    elapsed_ms: float = field(compare=False)

    @classmethod
    def from_result(cls, result: RunResult, elapsed_ms: float) -> RunSummary:
        violation = result.violation
        return cls(
            seed=result.seed,
            ok=violation is None,
            kind=None if violation is None else violation.kind,
            title=None if violation is None else violation.title,
            fingerprint=result.fingerprint,
            stats=result.stats,
            summary=result.summary,
            elapsed_ms=elapsed_ms,
        )

    def to_json(self) -> dict[str, Any]:
        return {
            "seed": self.seed,
            "ok": self.ok,
            "kind": self.kind,
            "title": self.title,
            "fingerprint": self.fingerprint,
            "stats": self.stats,
            "summary": self.summary,
            "elapsed_ms": round(self.elapsed_ms, 3),
        }


@dataclass
class Exploration:
    """Every seed that was run, in order, and how the exploration went."""

    scenario: str
    runs: list[RunSummary]
    elapsed_s: float
    #: Whether worker processes were actually used.
    parallel: bool

    @property
    def failures(self) -> list[RunSummary]:
        return [run for run in self.runs if not run.ok]

    @property
    def first_failure(self) -> RunSummary | None:
        return next((run for run in self.runs if not run.ok), None)

    def to_json(self) -> dict[str, Any]:
        return {
            "scenario": self.scenario,
            "runs": [run.to_json() for run in self.runs],
            "elapsed_s": round(self.elapsed_s, 6),
            "parallel": self.parallel,
        }


def explore(
    scenario: Scenario,
    seeds: Iterable[int],
    *,
    stop_after: int | None = 1,
    time_budget_s: float | None = None,
    on_result: Callable[[RunSummary], None] | None = None,
    workers: int = 1,
) -> Exploration:
    """Run ``scenario`` once per seed, in order, and summarise every run.

    ``stop_after`` ends the exploration at the N-th failing seed (``None``
    runs every seed). ``time_budget_s`` stops starting new runs once that much
    wall time has passed; ``seeds`` may then be endless. ``on_result`` is
    called after each run, in seed order.

    ``workers`` above one spreads the runs over that many processes. The
    summaries are the same as with one worker; only their timings differ.
    With a time budget, the few seeds already handed to a worker still finish.
    """
    if stop_after is not None and stop_after < 1:
        raise ValueError("stop_after must be at least 1, or None to run every seed")
    if workers < 1:
        raise ValueError("workers must be at least 1")
    started = time.perf_counter()
    deadline = None if time_budget_s is None else started + time_budget_s
    pool = _start_pool(scenario, workers) if workers > 1 else None
    in_time = _while_time_remains(seeds, deadline)
    if pool is None:
        summaries = _in_process(scenario, in_time)
    else:
        summaries = _in_workers(pool, scenario, in_time, in_flight=workers * _AHEAD)

    runs: list[RunSummary] = []
    failures = 0
    try:
        for summary in summaries:
            runs.append(summary)
            if on_result is not None:
                on_result(summary)
            if not summary.ok:
                failures += 1
                if failures == stop_after:
                    break
    finally:
        if pool is not None:
            _release(pool)
    return Exploration(scenario.name, runs, time.perf_counter() - started, pool is not None)


def _while_time_remains(seeds: Iterable[int], deadline: float | None) -> Iterator[int]:
    """The seeds, until the deadline passes. Asked just before each run starts."""
    for seed in seeds:
        if deadline is not None and time.perf_counter() >= deadline:
            return
        yield seed


def _run(scenario: Scenario, seed: int) -> RunSummary:
    started = time.perf_counter()
    result = scenario.run(seed)
    return RunSummary.from_result(result, (time.perf_counter() - started) * 1000)


def _in_process(scenario: Scenario, seeds: Iterable[int]) -> Iterator[RunSummary]:
    for seed in seeds:
        yield _run(scenario, seed)


def _in_workers(
    pool: Executor, scenario: Scenario, seeds: Iterator[int], *, in_flight: int
) -> Iterator[RunSummary]:
    """Summaries in seed order, while up to ``in_flight`` batches run ahead in the pool."""
    module, name = type(scenario).__module__, scenario.name
    pending: deque[Future[list[RunSummary]]] = deque()
    size = 1
    while batch := list(islice(seeds, size)):
        pending.append(pool.submit(_run_in_worker, module, name, batch))
        if len(pending) == in_flight:
            summaries = pending.popleft().result()
            size = _batch_size(summaries)
            yield from summaries
    while pending:
        yield from pending.popleft().result()


def _batch_size(summaries: list[RunSummary]) -> int:
    """How many seeds fill ``_BATCH_MS``, judging by the batch that just came back."""
    mean_ms = sum(run.elapsed_ms for run in summaries) / len(summaries)
    if mean_ms * _BATCH_MAX <= _BATCH_MS:
        return _BATCH_MAX
    return max(1, round(_BATCH_MS / mean_ms))


# ── Worker processes ──────────────────────────────────────────────────────
#
# The two functions below run in a worker. They are module-level functions
# because a worker started with "spawn" (the only way on Windows) imports this
# module afresh and looks them up by name.


def _run_in_worker(module: str, name: str, seeds: list[int]) -> list[RunSummary]:
    importlib.import_module(module)
    scenario = registered(name)
    return [_run(scenario, seed) for seed in seeds]


def _can_find(module: str, name: str) -> bool:
    """Does importing ``module`` in this process register a scenario called ``name``?"""
    try:
        importlib.import_module(module)
        registered(name)
    except (ImportError, KeyError):
        return False
    return True


def _start_pool(scenario: Scenario, workers: int) -> Executor | None:
    """A pool of processes that can each find ``scenario``, or None if there cannot be one."""
    if not _is_registered(scenario):
        return None
    try:
        # Imported here because it cannot be imported at all on a platform
        # without processes (CPython compiled to WebAssembly).
        import multiprocessing
        from concurrent.futures import ProcessPoolExecutor

        # Workers are always started with "spawn": a fresh interpreter that
        # imports the scenario's module. Linux would otherwise fork (it did by
        # default before Python 3.14), and a fork copies the parent's locks in
        # whatever state its other threads hold them. A pool released a moment
        # ago still has such a thread, so a second exploration could start a
        # worker that waits forever, and this process then never exits.
        pool = ProcessPoolExecutor(max_workers=workers,
                                   mp_context=multiprocessing.get_context("spawn"))
    except (ImportError, NotImplementedError, OSError, ValueError):
        return None
    try:
        found = pool.submit(_can_find, type(scenario).__module__, scenario.name).result()
    except (BrokenExecutor, OSError):
        found = False
    if not found:
        _release(pool)
        return None
    return pool


def _release(pool: Executor) -> None:
    """Shut the pool down without waiting for its processes to exit.

    Whatever the workers are still running has no reader, and a process can
    take half a second to go away (it does on Windows).
    """
    pool.shutdown(wait=False, cancel_futures=True)


def _is_registered(scenario: Scenario) -> bool:
    """A worker runs whatever is registered under the name, so it must be this object."""
    try:
        return registered(scenario.name) is scenario
    except KeyError:
        return False
