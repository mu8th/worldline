"""Shrinking: make a failing run as small as it can be while it still fails the same way.

A seed that fails usually comes with a plan full of things that have nothing
to do with the failure: a dozen faults of which one matters, a workload of
which two operations collide. Shrinking removes the rest. What is left is a
bug report somebody can read.

A plan is data, so shrinking is a search over smaller plans. Each candidate
is run with the same seed, and it is kept if the run still ends in a violation
of the same kind. The seed never changes, so a smaller run is identical to the
original up to the first moment something removed would have acted. That is
what keeps it recognisably the same failure. Four passes take turns until a
whole round of them changes nothing:

``duration``  End the run just after the violation and drop what was scheduled
              later. A violation raised by the scenario's final check sits at
              the very end of the run, so there is nothing to cut then.
``faults``    Delta debugging over the fault schedule.
``ops``       Delta debugging over the client operations.
``network``   Turn off random message loss, then random duplication.

Delta debugging (Zeller's ddmin, in the form that only ever removes) tries to
drop the list in a few large chunks first, since most of a schedule is usually
irrelevant, and halves the chunk on the way down to single items. A removal
that still reproduces is kept; one that does not is undone.

The result is 1-minimal: taking away any single remaining fault or operation
makes the failure go away or turn into another kind. That is a local minimum,
not a promise of the smallest plan there is. Removing one thing can make
another removable (with fewer operations around, a fault may stop mattering),
which is why the passes repeat. The last round changes nothing and so has
tried every single removal against the final plan. It costs little: the plan
is small by then, and a candidate already seen not to reproduce is not run a
second time.

``max_runs`` and ``time_budget_s`` bound the search. When either runs out the
best plan found so far is returned, and it may not be 1-minimal yet.
"""

from __future__ import annotations

import time
from collections.abc import Callable
from dataclasses import dataclass, replace
from typing import Any

from .scenario import Plan, RunResult, Scenario

#: How much of the run is kept after the violation when the duration is cut.
#: Later removals can move the violation a little; the margin leaves it room.
MARGIN_US = 50_000


@dataclass(frozen=True)
class ShrinkStep:
    """One attempt: a smaller plan was run to see whether the failure survives."""

    phase: str  #: ``"duration"``, ``"faults"``, ``"ops"`` or ``"network"``
    #: Indices into the original plan's faults and ops that this attempt removed.
    removed_faults: tuple[int, ...]
    removed_ops: tuple[int, ...]
    #: Whether the failure still happened. If so, the removal was kept.
    reproduced: bool
    #: The plan after this step: the attempt if it reproduced, else unchanged.
    faults_left: int
    ops_left: int
    duration_us: int

    def to_json(self) -> dict[str, Any]:
        return {
            "phase": self.phase,
            "removed_faults": list(self.removed_faults),
            "removed_ops": list(self.removed_ops),
            "reproduced": self.reproduced,
            "faults_left": self.faults_left,
            "ops_left": self.ops_left,
            "duration_us": self.duration_us,
        }


@dataclass
class ShrinkResult:
    """The smallest failing plan found, and how the search got there."""

    scenario: str
    seed: int
    kind: str  #: the violation kind every kept plan reproduces
    original: Plan
    minimal: Plan
    #: Indices into ``original.faults`` and ``original.ops`` that survive.
    kept_faults: tuple[int, ...]
    kept_ops: tuple[int, ...]
    steps: list[ShrinkStep]
    #: Times the scenario was run: once for the original plan, once per step.
    runs: int
    elapsed_s: float
    #: The minimal plan's run, with its trace and history kept.
    result: RunResult

    def to_json(self) -> dict[str, Any]:
        """Everything except ``result``; rerun ``minimal`` with the seed to get that back."""
        return {
            "scenario": self.scenario,
            "seed": self.seed,
            "kind": self.kind,
            "original": self.original.to_json(),
            "minimal": self.minimal.to_json(),
            "kept_faults": list(self.kept_faults),
            "kept_ops": list(self.kept_ops),
            "steps": [step.to_json() for step in self.steps],
            "runs": self.runs,
            "elapsed_s": round(self.elapsed_s, 6),
        }


def shrink(
    scenario: Scenario,
    seed: int,
    plan: Plan | None = None,
    *,
    kind: str | None = None,
    max_runs: int = 2000,
    time_budget_s: float | None = None,
    on_step: Callable[[ShrinkStep], None] | None = None,
) -> ShrinkResult:
    """Shrink a failing run of ``scenario`` to a 1-minimal plan.

    ``plan`` defaults to the plan the seed implies. The failure to preserve is
    the violation kind of that first run; pass ``kind`` to insist on a
    particular one. Raises ``ValueError`` if the starting plan does not fail
    (or fails some other way than ``kind``). ``on_step`` is called after every
    attempt.
    """
    if max_runs < 1:
        raise ValueError("max_runs must be at least 1: the starting plan is always run once")
    started = time.perf_counter()
    original = scenario.plan(seed) if plan is None else plan
    first = scenario.run(seed, original, keep_trace=True)
    if first.violation is None:
        raise ValueError(f"{scenario.name} seed {seed} does not fail: there is nothing to shrink")
    if kind is not None and first.violation.kind != kind:
        raise ValueError(
            f"{scenario.name} seed {seed} fails with {first.violation.kind!r}, not {kind!r}"
        )
    deadline = None if time_budget_s is None else started + time_budget_s
    search = _Search(scenario, seed, first, max_runs, deadline, on_step)
    search.run()
    return ShrinkResult(
        scenario=scenario.name,
        seed=seed,
        kind=search.kind,
        original=original,
        minimal=search.result.plan,
        kept_faults=search.best.faults,
        kept_ops=search.best.ops,
        steps=search.steps,
        runs=search.runs,
        elapsed_s=time.perf_counter() - started,
        result=search.result,
    )


@dataclass(frozen=True)
class _Subplan:
    """A candidate, described by what it keeps of the original plan."""

    faults: tuple[int, ...]  #: indices into the original plan's faults
    ops: tuple[int, ...]  #: indices into the original plan's ops
    duration_us: int
    drop_rate: float
    duplicate_rate: float

    @staticmethod
    def whole(plan: Plan) -> _Subplan:
        return _Subplan(
            faults=tuple(range(len(plan.faults))),
            ops=tuple(range(len(plan.ops))),
            duration_us=plan.duration_us,
            drop_rate=plan.net.drop_rate,
            duplicate_rate=plan.net.duplicate_rate,
        )

    def of(self, original: Plan) -> Plan:
        """The plan this stands for. A new one: plans are never modified."""
        return original.with_(
            faults=tuple(original.faults[i] for i in self.faults),
            ops=tuple(original.ops[i] for i in self.ops),
            duration_us=self.duration_us,
            net=replace(
                original.net, drop_rate=self.drop_rate, duplicate_rate=self.duplicate_rate
            ),
        )


class _BudgetSpent(Exception):
    """Raised by an attempt that may not run, to end the search where it stands."""


class _Search:
    """The state of one shrink: the best failing plan so far and how it was reached."""

    def __init__(
        self,
        scenario: Scenario,
        seed: int,
        first: RunResult,
        max_runs: int,
        deadline: float | None,
        on_step: Callable[[ShrinkStep], None] | None,
    ) -> None:
        self._scenario = scenario
        self._seed = seed
        self._original = first.plan
        self._max_runs = max_runs
        self._deadline = deadline
        self._on_step = on_step
        #: Candidates already seen not to reproduce. Runs are deterministic, so
        #: none of them needs to be run again.
        self._rejected: set[_Subplan] = set()
        self.kind = first.violation.kind
        self.best = _Subplan.whole(first.plan)
        self.result = first
        self.steps: list[ShrinkStep] = []
        self.runs = 1

    def run(self) -> None:
        """Take the four passes in turn until a whole round changes nothing."""
        try:
            while self._round():
                pass
        except _BudgetSpent:
            pass

    def _round(self) -> bool:
        before = self.best
        self._cut_duration()
        self._ddmin("faults")
        self._ddmin("ops")
        self._quiet_network()
        return self.best != before

    # ── The passes ────────────────────────────────────────────────────────

    def _cut_duration(self) -> None:
        """End the run just after the violation; drop what was scheduled later."""
        best, original = self.best, self._original
        end_us = min(self.result.violation.at_us + MARGIN_US, best.duration_us)
        if end_us == best.duration_us:
            return  # the violation is at the end already, as one from the final check always is
        shorter = replace(
            best,
            faults=tuple(i for i in best.faults if original.faults[i].at_us <= end_us),
            ops=tuple(i for i in best.ops if original.ops[i][0] <= end_us),
            duration_us=end_us,
        )
        self._attempt("duration", shorter)

    def _ddmin(self, part: str) -> None:
        """Remove chunks of the faults or of the ops, halving the chunk down to one item."""
        size = len(getattr(self.best, part))
        while size:
            start = 0
            while start < len(kept := getattr(self.best, part)):
                without_chunk = kept[:start] + kept[start + size:]
                if not self._attempt(part, replace(self.best, **{part: without_chunk})):
                    start += size
            size //= 2

    def _quiet_network(self) -> None:
        """Turn off random loss, then random duplication, if the failure can do without."""
        for rate in ("drop_rate", "duplicate_rate"):
            if getattr(self.best, rate):
                self._attempt("network", replace(self.best, **{rate: 0.0}))

    # ── One attempt ───────────────────────────────────────────────────────

    def _attempt(self, phase: str, candidate: _Subplan) -> bool:
        """Run ``candidate``. If the failure is still there it becomes the best so far."""
        if candidate in self._rejected:
            return False
        if self._budget_spent():
            raise _BudgetSpent
        result = self._scenario.run(self._seed, candidate.of(self._original), keep_trace=True)
        self.runs += 1
        reproduced = result.violation is not None and result.violation.kind == self.kind
        before = self.best
        if reproduced:
            self.best, self.result = candidate, result
        else:
            self._rejected.add(candidate)
        step = ShrinkStep(
            phase=phase,
            removed_faults=tuple(i for i in before.faults if i not in candidate.faults),
            removed_ops=tuple(i for i in before.ops if i not in candidate.ops),
            reproduced=reproduced,
            faults_left=len(self.best.faults),
            ops_left=len(self.best.ops),
            duration_us=self.best.duration_us,
        )
        self.steps.append(step)
        if self._on_step is not None:
            self._on_step(step)
        return reproduced

    def _budget_spent(self) -> bool:
        if self.runs >= self._max_runs:
            return True
        return self._deadline is not None and time.perf_counter() >= self._deadline
