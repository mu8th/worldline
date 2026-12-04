"""Scenarios: a system, a workload and a fault profile, runnable from a seed.

A :class:`Scenario` ties together everything needed to turn one integer into
one complete run:

* which processes exist and what code they run (:meth:`Scenario.build`),
* what clients ask of them and what goes wrong while they do
  (:meth:`Scenario.plan`, which derives a :class:`Plan` from the seed), and
* what must be true at the end (:meth:`Scenario.check`).

The :class:`Plan` is plain data: a fault schedule, a list of client operations,
a duration and network settings. ``run(seed)`` uses the plan the seed implies;
``run(seed, plan)`` uses the plan it is given. That second form is what makes
shrinking and interactive fault injection possible: keep the seed (the run
then stays the same up to the first moment the two plans differ), change the
plan, see what happens.

Exploring, shrinking, the CLI and the JSON API all work on this interface and
know nothing about any particular system.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import Sequence
from dataclasses import dataclass, field, replace
from typing import Any

from .disk import DiskConfig
from .faults import CHAOS, Fault, FaultProfile, generate, install, install_one, schedule_from_json
from .history import Op
from .loop import STEPS
from .network import NetConfig
from .rng import Rng
from .world import Violation, World

#: One scheduled client operation: ``(at_us, client_index, kind, key, arg)``.
#: ``client_index`` counts clients from 0. A client runs its operations in
#: order, one at a time, never starting one before its ``at_us``.
PlannedOp = tuple[int, int, str, Any, Any]


@dataclass(frozen=True)
class Plan:
    """Everything that varies between two runs of the same scenario and seed."""

    faults: tuple[Fault, ...] = ()
    ops: tuple[PlannedOp, ...] = ()
    duration_us: int = 3_000_000
    net: NetConfig = field(default_factory=NetConfig)

    def to_json(self) -> dict[str, Any]:
        return {
            "faults": [fault.to_json() for fault in self.faults],
            "ops": [_op_to_json(op) for op in self.ops],
            "duration_us": self.duration_us,
            "net": {
                "latency_us": list(self.net.latency_us),
                "drop_rate": self.net.drop_rate,
                "duplicate_rate": self.net.duplicate_rate,
            },
        }

    @staticmethod
    def from_json(data: dict[str, Any]) -> Plan:
        """Read a plan as :meth:`to_json` writes it. Every field is required: a
        default here would be the kernel's, not the scenario's, and would
        quietly change the network or the length of the run."""
        net = data["net"]
        return Plan(
            faults=tuple(schedule_from_json(data["faults"])),
            ops=tuple(_op_from_json(op) for op in data["ops"]),
            duration_us=int(data["duration_us"]),
            net=NetConfig(
                latency_us=tuple(net["latency_us"]),
                drop_rate=float(net["drop_rate"]),
                duplicate_rate=float(net["duplicate_rate"]),
            ),
        )

    def with_(self, **changes: Any) -> Plan:
        """A copy with some fields replaced."""
        return replace(self, **changes)


def _op_to_json(op: PlannedOp) -> list[Any]:
    at_us, client, kind, key, arg = op
    return [at_us, client, kind, key, list(arg) if isinstance(arg, tuple) else arg]


def _op_from_json(op: Sequence[Any]) -> PlannedOp:
    at_us, client, kind, key, arg = op
    if isinstance(arg, list):
        arg = tuple(arg)
    return (int(at_us), int(client), str(kind), key, arg)


@dataclass
class RunResult:
    """The outcome of one run."""

    scenario: str
    seed: int
    plan: Plan
    violation: Violation | None
    #: Hex SHA-256 of the trace. Equal fingerprints mean identical executions.
    fingerprint: str
    #: Kernel counters: virtual_us, steps, events, messages, delivered, lost.
    stats: dict[str, int]
    #: A small scenario-specific digest (who led when, how many operations
    #: succeeded, ...) cheap enough to keep for every explored seed.
    summary: dict[str, Any]
    #: Process id -> display name.
    names: dict[int, str]
    #: The full trace and client history, when the run was asked to keep them.
    trace: list[tuple[Any, ...]] | None = None
    history: list[Op] | None = None

    @property
    def ok(self) -> bool:
        return self.violation is None


class Scenario(ABC):
    """Base class for scenarios. Subclass it, set the attributes, implement ``build``."""

    #: Short stable identifier, e.g. ``"raft-stale-read"``.
    name: str = ""
    #: One line for menus.
    title: str = ""
    #: A paragraph: what the system is, what is being checked.
    description: str = ""
    #: Number of server nodes.
    nodes: int = 3
    #: Number of client processes.
    clients: int = 2
    #: How long a run lasts in virtual time.
    duration_us: int = 3_000_000
    #: How hostile the generated fault schedule is.
    profile: FaultProfile = CHAOS
    net: NetConfig = NetConfig()
    disk: DiskConfig = DiskConfig()
    #: Callback budget per run; exceeding it is reported as a livelock.
    max_steps: int = 2_000_000

    # ── What a subclass provides ──────────────────────────────────────────

    @abstractmethod
    def build(self, world: World, plan: Plan) -> Any:
        """Add this scenario's processes to ``world``.

        Whatever is returned is handed back to :meth:`check` and
        :meth:`summarize` as ``state``.
        """

    def workload(self, rng: Rng) -> list[PlannedOp]:
        """The client operations a seed implies. Default: none."""
        return []

    def check(self, world: World, state: Any) -> None:
        """Checks that need the whole run (linearizability, final state).

        Called once after a run that reached its full duration without a
        violation. Report a failure with ``world.fail(kind, title, detail)``.
        The default checks nothing.
        """
        return None

    def summarize(self, world: World, state: Any) -> dict[str, Any]:
        """A small JSON-friendly digest of the run. Default: empty."""
        return {}

    # ── What everything else calls ────────────────────────────────────────

    def plan(self, seed: int) -> Plan:
        """The plan ``seed`` implies: its fault schedule and its workload."""
        rng = Rng(seed, "plan")
        faults = generate(rng.fork("faults"), range(self.nodes), self.duration_us, self.profile)
        ops = sorted(self.workload(rng.fork("workload")), key=lambda op: (op[0], op[1]))
        return Plan(tuple(faults), tuple(ops), self.duration_us, self.net)

    def run(
        self,
        seed: int,
        plan: Plan | None = None,
        *,
        keep_trace: bool = False,
        until_us: int | None = None,
    ) -> RunResult:
        """Execute one run and return what happened.

        ``until_us`` stops the run early (for stepping through it); the final
        checks are skipped when the run did not reach the plan's duration.
        """
        session = Session(self, seed, plan, keep_trace=keep_trace)
        try:
            return session.advance(until_us)
        finally:
            session.close()

    def open(self, seed: int, plan: Plan | None = None, *, keep_trace: bool = True) -> Session:
        """Start a run that can be stepped and have faults injected as it goes."""
        return Session(self, seed, plan, keep_trace=keep_trace)


class Session:
    """One run, held open so it can be advanced a step at a time.

    ``advance`` moves virtual time forward; ``inject`` adds a fault to the
    future. A session that had faults injected along the way produces exactly
    the trace a fresh ``run(seed, session.plan)`` would: injecting only edits
    the plan, and faults are scheduled so that their place in the order of
    events does not depend on when they were added.
    """

    def __init__(
        self, scenario: Scenario, seed: int, plan: Plan | None = None, *, keep_trace: bool = True
    ) -> None:
        self.scenario = scenario
        self.seed = seed
        self.plan = plan if plan is not None else scenario.plan(seed)
        self.keep_trace = keep_trace
        self.world = World(seed, net=self.plan.net, disk=scenario.disk, keep_trace=keep_trace)
        self.state = scenario.build(self.world, self.plan)
        install(self.world, self.plan.faults)
        self._steps_left = scenario.max_steps
        self._checked = False

    @property
    def now_us(self) -> int:
        return self.world.now_us

    @property
    def finished(self) -> bool:
        """True once the run can go no further: it failed or reached its duration."""
        return self.world.violation is not None or self.world.now_us >= self.plan.duration_us

    def inject(self, fault: Fault) -> None:
        """Add a fault to the rest of the run. Its time must be in the future."""
        if fault.at_us <= self.world.now_us:
            raise ValueError(
                f"cannot inject a fault at {fault.at_us} us: the run is already at "
                f"{self.world.now_us} us"
            )
        # A stable sort keeps faults that share an instant in the order they
        # were added, which is the order a fresh run of this plan fires them.
        faults = sorted((*self.plan.faults, fault), key=lambda f: f.at_us)
        self.plan = self.plan.with_(faults=tuple(faults))
        install_one(self.world, fault)

    def advance(self, until_us: int | None = None) -> RunResult:
        """Run up to ``until_us`` (default: the plan's full duration)."""
        scenario, world, plan = self.scenario, self.world, self.plan
        end_us = plan.duration_us if until_us is None else min(until_us, plan.duration_us)
        if world.violation is None and (end_us > world.now_us or world.loop.steps == 0):
            before = world.loop.steps
            reason = world.run(until_us=end_us, max_steps=self._steps_left)
            self._steps_left -= world.loop.steps - before
            if reason == STEPS:
                world.fail(
                    "livelock",
                    f"the run was still busy after {scenario.max_steps:,} callbacks",
                    "Some process is spinning without letting virtual time advance.",
                )
        if world.violation is None and world.now_us >= plan.duration_us and not self._checked:
            self._checked = True
            scenario.check(world, self.state)
        return self.result()

    def result(self) -> RunResult:
        """The run so far."""
        world = self.world
        keep = self.keep_trace
        return RunResult(
            scenario=self.scenario.name,
            seed=self.seed,
            plan=self.plan,
            violation=world.violation,
            fingerprint=world.trace.fingerprint(),
            stats=world.stats(),
            summary=self.scenario.summarize(world, self.state),
            names={pid: proc.name for pid, proc in world.procs.items()},
            # A copy: closing the world runs the callbacks still due at this
            # instant, and what they record must not join a trace whose
            # fingerprint has been taken.
            trace=list(world.trace.events) if keep else None,
            history=list(world.history.ops) if keep else None,
        )

    def close(self) -> None:
        self.world.close()


# ── Registry ──────────────────────────────────────────────────────────────

_REGISTRY: dict[str, Scenario] = {}


def register(scenario: Scenario) -> Scenario:
    """Make a scenario available by name to the CLI and the API."""
    if not scenario.name:
        raise ValueError("a scenario needs a name")
    if scenario.name in _REGISTRY and _REGISTRY[scenario.name] is not scenario:
        raise ValueError(f"scenario {scenario.name!r} is already registered")
    _REGISTRY[scenario.name] = scenario
    return scenario


def get(name: str) -> Scenario:
    """Look a scenario up by name."""
    try:
        return _REGISTRY[name]
    except KeyError:
        known = ", ".join(sorted(_REGISTRY)) or "none"
        raise KeyError(f"unknown scenario {name!r} (known: {known})") from None


def names() -> list[str]:
    """Names of every registered scenario, in registration order."""
    return list(_REGISTRY)
