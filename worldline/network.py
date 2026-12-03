"""The simulated network: latency, loss, duplication and partitions.

Processes never share memory; they exchange messages through
:meth:`Network.send`. For every message the network decides, from its own
random stream, how long the message takes and whether it is lost or
duplicated. Unequal delays reorder messages on their own, so reordering needs
no separate knob.

Partitions are symmetric. :meth:`Network.partition` splits the listed
endpoints into groups that cannot reach each other; endpoints that are not
listed (clients, usually) can still reach everyone, which is exactly the
situation that exposes a deposed leader still answering reads. A message is
lost if its link is cut when it is sent or when it would arrive.

Messages are passed by reference. Make them immutable (frozen dataclasses,
tuples), as they would be after crossing a real wire.
"""

from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

from .trace import CUT, DEAD, DROPPED, SENT

if TYPE_CHECKING:
    from .world import World


@dataclass(frozen=True)
class NetConfig:
    #: One-way delay, uniform in ``[lo, hi]`` microseconds.
    latency_us: tuple[int, int] = (2_000, 12_000)
    #: Probability that a message is silently lost.
    drop_rate: float = 0.0
    #: Probability that a message is delivered twice.
    duplicate_rate: float = 0.0


class Network:
    """Message transport between the processes of one :class:`World`."""

    def __init__(self, world: World, config: NetConfig | None = None) -> None:
        self._world = world
        self._rng = world.rng.fork("net")
        config = config or NetConfig()
        self.latency_us = config.latency_us
        self.drop_rate = config.drop_rate
        self.duplicate_rate = config.duplicate_rate
        self._group_of: dict[int, int] = {}
        self._cut: dict[tuple[int, int], None] = {}
        #: Bumped whenever the partition layout changes, and whenever the loss
        #: rate is set. A timed fault remembers the value it saw and undoes
        #: itself only if nothing has replaced it since.
        self.partitions = 0
        self.loss_epoch = 0
        self._next_id = 0
        self.sent = 0
        self.delivered = 0
        self.lost = 0

    # ── Sending ───────────────────────────────────────────────────────────

    def send(self, src: int, dst: int, message: Any) -> None:
        """Send ``message`` from ``src`` to ``dst``; it may arrive later, twice, or never."""
        world = self._world
        rng = self._rng
        lo, hi = self.latency_us
        # Always draw the same four numbers per message, whatever the current
        # settings are. Turning loss off (while shrinking a failure, say) then
        # leaves every other message's delay exactly as it was.
        delay_us = rng.randint(lo, hi)
        dropped = rng.chance(self.drop_rate)
        duplicated = rng.chance(self.duplicate_rate)
        extra_us = rng.randint(lo, hi)

        self._next_id += 1
        mid = self._next_id
        self.sent += 1
        label = getattr(message, "label", None) or type(message).__name__
        tag = getattr(message, "term", -1)
        now_us = world.loop._now_us

        if self.blocked(src, dst):
            self.lost += 1
            world.emit("msg", mid, src, dst, label, tag, -1, CUT)
            return
        if dropped:
            self.lost += 1
            world.emit("msg", mid, src, dst, label, tag, -1, DROPPED)
            return
        arrive_us = now_us + delay_us
        world.emit("msg", mid, src, dst, label, tag, arrive_us, SENT)
        world.loop.call_at_us(arrive_us, self._arrive, mid, src, dst, message)
        if duplicated:
            self._next_id += 1
            copy_id = self._next_id
            self.sent += 1
            copy_us = arrive_us + extra_us
            world.emit("msg", copy_id, src, dst, label, tag, copy_us, SENT)
            world.loop.call_at_us(copy_us, self._arrive, copy_id, src, dst, message)

    def _arrive(self, mid: int, src: int, dst: int, message: Any) -> None:
        world = self._world
        proc = world.procs.get(dst)
        if proc is None or not proc.up:
            self.lost += 1
            world.emit("lost", mid, DEAD)
            return
        if self.blocked(src, dst):
            self.lost += 1
            world.emit("lost", mid, CUT)
            return
        self.delivered += 1
        proc.ctx._inbox.put((src, message))

    # ── Partitions ────────────────────────────────────────────────────────

    def blocked(self, a: int, b: int) -> bool:
        """True if no message can currently pass between ``a`` and ``b``."""
        if self._cut and ((a, b) if a < b else (b, a)) in self._cut:
            return True
        groups = self._group_of
        if groups:
            ga = groups.get(a)
            if ga is not None:
                gb = groups.get(b)
                return gb is not None and ga != gb
        return False

    def partition(self, *groups: Iterable[int]) -> None:
        """Split the listed endpoints into groups that cannot reach each other."""
        self._group_of = {}
        self.partitions += 1
        listing = []
        for index, group in enumerate(groups):
            members = sorted(group)
            listing.append(members)
            for pid in members:
                self._group_of[pid] = index
        self._world.emit("partition", listing)

    def heal(self) -> None:
        """Remove every partition and every cut link."""
        self._group_of = {}
        self._cut = {}
        self.partitions += 1
        self._world.emit("heal")

    def cut(self, a: int, b: int) -> None:
        """Cut the single link between ``a`` and ``b`` (both directions)."""
        self._cut[(a, b) if a < b else (b, a)] = None
        self._world.emit("cut", a, b)

    def mend(self, a: int, b: int) -> None:
        """Restore the single link between ``a`` and ``b``."""
        self._cut.pop((a, b) if a < b else (b, a), None)
        self._world.emit("mend", a, b)

    def configure(
        self,
        *,
        drop_rate: float | None = None,
        latency_us: tuple[int, int] | None = None,
        duplicate_rate: float | None = None,
    ) -> None:
        """Change loss, delay or duplication from now on."""
        if drop_rate is not None:
            self.drop_rate = drop_rate
            self.loss_epoch += 1
        if latency_us is not None:
            self.latency_us = (int(latency_us[0]), int(latency_us[1]))
        if duplicate_rate is not None:
            self.duplicate_rate = duplicate_rate
        self._world.emit(
            "netcfg", round(self.drop_rate * 1_000_000), self.latency_us[0], self.latency_us[1]
        )
