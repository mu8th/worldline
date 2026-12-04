"""Faults as data.

A fault schedule is a plain list of :class:`Fault` values, each saying *when*
and *what*. Because the schedule is data and not code, it can be generated from
a seed, saved next to a bug report, replayed exactly, edited by hand, and
shrunk: remove faults one at a time and keep each removal that still
reproduces the failure, until only the faults that matter are left.

Kinds and their arguments:

==============  ============================================================
``crash``       ``(target,)`` or ``(target, down_us)``. With ``down_us`` the
                process restarts by itself after that long.
``restart``     ``(pid,)``
``partition``   ``(groups,)`` or ``(groups, duration_us)`` where ``groups`` is
                a tuple of tuples of process ids. With a duration the
                partition heals by itself.
``isolate``     ``(target,)`` or ``(target, duration_us)``: cut one node off
                from every other node.
``heal``        ``()`` removes every partition and cut.
``cut``         ``(a, b)`` or ``(a, b, duration_us)``: one link, both directions.
``mend``        ``(a, b)``
``loss``        ``(ppm,)`` or ``(ppm, duration_us)``: drop that many messages
                per million; with a duration, loss returns to zero after it.
``latency``     ``(lo_us, hi_us)``
==============  ============================================================

A ``target`` is a process id or the string ``"leader"``, resolved when the
fault fires: "crash whoever leads at 1.2 s" is a far better bug-finder than
"crash node 3 at 1.2 s", and it stays meaningful while the schedule shrinks.

Every fault is safe to apply in any state (crashing a dead process or healing
a whole network does nothing), so any subset of a schedule is itself a valid
schedule. Shrinking relies on that.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

from .rng import Rng
from .world import FAULT_RANK, World

KINDS = frozenset(
    {"crash", "restart", "partition", "isolate", "heal", "cut", "mend", "loss", "latency"}
)


@dataclass(frozen=True)
class Fault:
    """One scheduled fault."""

    at_us: int
    kind: str
    args: tuple[Any, ...] = ()

    def __post_init__(self) -> None:
        if self.kind not in KINDS:
            raise ValueError(f"unknown fault kind {self.kind!r}")

    def to_json(self) -> list[Any]:
        return [self.at_us, self.kind, *(_listify(a) for a in self.args)]

    @staticmethod
    def from_json(data: Sequence[Any]) -> Fault:
        at_us, kind, *args = data
        return Fault(int(at_us), str(kind), tuple(_tuplify(a) for a in args))

    def describe(self, names: dict[int, str] | None = None) -> str:
        """One readable line, e.g. ``crash the leader for 120 ms``."""
        names = names or {}

        def who(target: Any) -> str:
            return "the leader" if target == "leader" else names.get(target, f"n{target + 1}")

        def span(index: int) -> str:
            return f" for {_ms(self.args[index])}" if len(self.args) > index else ""

        kind, args = self.kind, self.args
        if kind == "crash":
            return f"crash {who(args[0])}{span(1)}"
        if kind == "restart":
            return f"restart {who(args[0])}"
        if kind == "partition":
            sides = " | ".join(" ".join(who(p) for p in group) for group in args[0])
            return f"partition {sides}{span(1)}"
        if kind == "isolate":
            return f"isolate {who(args[0])}{span(1)}"
        if kind == "heal":
            return "heal the network"
        if kind == "cut":
            return f"cut the link {who(args[0])} to {who(args[1])}{span(2)}"
        if kind == "mend":
            return f"restore the link {who(args[0])} to {who(args[1])}"
        if kind == "loss":
            return f"drop {args[0] / 10_000:g}% of messages{span(1)}"
        return f"set latency to {_ms(args[0])} to {_ms(args[1])}"


def _ms(us: int) -> str:
    return f"{us / 1000:g} ms"


def _listify(value: Any) -> Any:
    return [_listify(v) for v in value] if isinstance(value, (tuple, list)) else value


def _tuplify(value: Any) -> Any:
    return tuple(_tuplify(v) for v in value) if isinstance(value, (tuple, list)) else value


def schedule_to_json(faults: Sequence[Fault]) -> list[list[Any]]:
    return [fault.to_json() for fault in faults]


def schedule_from_json(data: Sequence[Sequence[Any]]) -> list[Fault]:
    return [Fault.from_json(item) for item in data]


# ── Applying ──────────────────────────────────────────────────────────────


def install(world: World, faults: Sequence[Fault]) -> None:
    """Arrange for every fault in the schedule to fire at its time."""
    for fault in faults:
        install_one(world, fault)


def install_one(world: World, fault: Fault) -> None:
    """Arrange for one fault to fire at its time, before anything else due then.

    Installed before a run starts, a plan's faults would come first among the
    world's callbacks at their instant anyway. A fault injected into a running
    session is requested after the callbacks earlier faults left behind (a
    timed restart, say); the rank puts it ahead of them, where a fresh run of
    the same plan has it.
    """
    world.loop.call_at_us(fault.at_us, apply, world, fault, rank=FAULT_RANK)


def apply(world: World, fault: Fault) -> None:
    """Apply one fault to the world right now."""
    kind, args = fault.kind, fault.args
    net = world.net
    if kind == "crash":
        pid = world.resolve(args[0])
        if pid is not None and world.crash(pid) and len(args) > 1:
            world.after(int(args[1]), world.restart, pid)
    elif kind == "restart":
        pid = world.resolve(args[0])
        if pid is not None:
            world.restart(pid)
    elif kind == "partition":
        net.partition(*args[0])
        if len(args) > 1:
            world.after(int(args[1]), _heal_if_unchanged, world, net.partitions)
    elif kind == "isolate":
        pid = world.resolve(args[0])
        if pid is not None:
            net.partition([pid], [p for p in world.node_ids if p != pid])
            if len(args) > 1:
                world.after(int(args[1]), _heal_if_unchanged, world, net.partitions)
    elif kind == "heal":
        net.heal()
    elif kind == "cut":
        net.cut(args[0], args[1])
        if len(args) > 2:
            world.after(int(args[2]), net.mend, args[0], args[1])
    elif kind == "mend":
        net.mend(args[0], args[1])
    elif kind == "loss":
        net.configure(drop_rate=args[0] / 1_000_000)
        if len(args) > 1:
            world.after(int(args[1]), _end_loss, world, net.loss_epoch)
    elif kind == "latency":
        net.configure(latency_us=(int(args[0]), int(args[1])))


def _heal_if_unchanged(world: World, epoch: int) -> None:
    # A timed partition heals itself only if no later partition replaced it.
    if world.net.partitions == epoch:
        world.net.heal()


def _end_loss(world: World, epoch: int) -> None:
    if world.net.loss_epoch == epoch:
        world.net.configure(drop_rate=0.0)


# ── Generating ────────────────────────────────────────────────────────────


@dataclass(frozen=True)
class FaultProfile:
    """How hostile a generated schedule is. Rates are events per virtual second."""

    crash_rate: float = 0.0
    partition_rate: float = 0.0
    loss_rate: float = 0.0
    #: How long a crashed process stays down.
    crash_us: tuple[int, int] = (20_000, 400_000)
    #: How long a partition lasts.
    partition_us: tuple[int, int] = (60_000, 600_000)
    #: How long a burst of message loss lasts, and how severe it is.
    loss_us: tuple[int, int] = (50_000, 400_000)
    loss_ppm: tuple[int, int] = (50_000, 400_000)
    #: Chance that a crash or an isolation aims at the current leader.
    aim_at_leader: float = 0.5
    #: No faults before this time, so the system can start up.
    quiet_us: int = 0


CALM = FaultProfile()
CRASHES = FaultProfile(crash_rate=2.0)
PARTITIONS = FaultProfile(partition_rate=2.0)
CHAOS = FaultProfile(crash_rate=1.5, partition_rate=1.5, loss_rate=0.5)

#: Generation works in fixed slots so it needs no logarithms: transcendental
#: functions are the one place floating point differs between platforms.
_SLOT_US = 10_000


def generate(
    rng: Rng, nodes: Sequence[int], duration_us: int, profile: FaultProfile
) -> list[Fault]:
    """Draw a fault schedule for ``nodes`` covering ``duration_us``."""
    faults: list[Fault] = []
    nodes = list(nodes)
    if not nodes:
        return faults
    slot_s = _SLOT_US / 1_000_000
    for at_us in range(max(0, profile.quiet_us), duration_us, _SLOT_US):
        # Three draws per slot whatever the rates are, so changing one rate
        # leaves the timing of the other fault classes untouched.
        crash = rng.chance(profile.crash_rate * slot_s)
        split = rng.chance(profile.partition_rate * slot_s)
        loss = rng.chance(profile.loss_rate * slot_s)
        if crash:
            target: Any = "leader" if rng.chance(profile.aim_at_leader) else rng.choice(nodes)
            faults.append(Fault(at_us, "crash", (target, rng.randint(*profile.crash_us))))
        if split and len(nodes) > 1:
            length = rng.randint(*profile.partition_us)
            if rng.chance(profile.aim_at_leader):
                faults.append(Fault(at_us, "isolate", ("leader", length)))
            else:
                shuffled = list(nodes)
                rng.shuffle(shuffled)
                size = rng.randint(1, len(nodes) - 1)
                groups = (tuple(sorted(shuffled[:size])), tuple(sorted(shuffled[size:])))
                faults.append(Fault(at_us, "partition", (groups, length)))
        if loss:
            ppm = rng.randint(*profile.loss_ppm)
            faults.append(Fault(at_us, "loss", (ppm, rng.randint(*profile.loss_us))))
    return faults
