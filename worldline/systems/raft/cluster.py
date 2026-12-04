"""Assembling a cluster in a world, and summing a run up.

:func:`build_cluster` is the one place that knows how the parts fit: it adds
the node processes to a :class:`~worldline.world.World`, attaches the
:class:`~worldline.systems.raft.checks.RaftChecker` and returns a
:class:`RaftCluster`. The methods of the cluster take the world as an
argument, so they line up with the hooks of
:class:`worldline.scenario.Scenario`::

    def build(self, world, plan):
        cluster = build_cluster(world, self.nodes, self.config)
        cluster.add_clients(world, plan.ops, self.clients)
        return cluster

    def check(self, world, cluster):
        cluster.final_check(world)

    def summarize(self, world, cluster):
        return cluster.summary(world)
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

from worldline.history import OK
from worldline.scenario import PlannedOp
from worldline.trace import Event
from worldline.world import Context, World

from .checks import RaftChecker
from .client import kv_client
from .config import RaftConfig
from .node import CANDIDATE, LEADER, RaftNode

#: The leader id that stands for "nobody leads" in a summary.
NOBODY = -1


class LeaderTimeline:
    """Who led when, and a few totals: what a dashboard shows for every seed.

    The timeline answers "who is the leader right now?" from the outside. A
    node becomes the answer when it announces leadership of a term higher than
    any led before. It stops being the answer when it crashes, when it
    announces any other role, or when a leader of a higher term appears. A
    deposed leader that has not noticed yet is therefore not counted: the
    cluster has moved on, whatever that node believes.
    """

    def __init__(self, world: World) -> None:
        #: ``[time_ms, leader_pid, term]``, one entry per change, in time order.
        self.leaders: list[list[int]] = [[0, NOBODY, 0]]
        #: How many times a node started an election.
        self.elections = 0
        #: The highest term any node reached.
        self.max_term = 0
        #: The highest log index any node committed.
        self.committed = 0
        self._leader = NOBODY
        self._leader_term = 0
        world.observe(self._observe)

    def _observe(self, event: Event) -> None:
        kind = event[1]
        if kind == "role":
            at_us, _kind, pid, role, term = event
            if term > self.max_term:
                self.max_term = term
            if role == CANDIDATE:
                self.elections += 1
            if role == LEADER:
                if term > self._leader_term:
                    self._leader, self._leader_term = pid, term
                    self.leaders.append([at_us // 1000, pid, term])
            elif pid == self._leader:
                self._nobody_leads(at_us)
        elif kind == "crash":
            if event[2] == self._leader:
                self._nobody_leads(event[0])
        elif kind == "commit" and event[3] > self.committed:
            self.committed = event[3]

    def _nobody_leads(self, at_us: int) -> None:
        self._leader = NOBODY
        self.leaders.append([at_us // 1000, NOBODY, self.max_term])


class RaftCluster:
    """The nodes of one cluster and the observers attached to it."""

    def __init__(
        self,
        config: RaftConfig,
        nodes: dict[int, RaftNode],
        checker: RaftChecker,
        timeline: LeaderTimeline,
    ) -> None:
        self.config = config
        #: Process id -> the node object of its current incarnation. Filled in
        #: as processes boot, and replaced when one restarts; while a process
        #: is down its entry is the incarnation that crashed.
        self.nodes = nodes
        self.checker = checker
        self.timeline = timeline

    def add_clients(self, world: World, ops: Sequence[PlannedOp], clients: int) -> None:
        """Add ``clients`` client processes and give each its share of ``ops``.

        ``ops`` is every planned operation of the run; the second field of
        each says which client, counted from 0, runs it.
        """
        for index in range(clients):
            world.add_client(kv_client([op for op in ops if op[1] == index], self.config))

    def final_check(self, world: World) -> None:
        """Run the checks that need the run to be over. Call once, at the end."""
        if world.violation is None:
            self.checker.final_check()

    def summary(self, world: World) -> dict[str, Any]:
        """A small JSON-friendly digest of the run so far.

        ``leaders`` is a list of ``[time_ms, leader_pid, term]``, one entry for
        every change of leader, starting with ``[0, -1, 0]``; ``-1`` means
        nobody leads, and its term is the highest any node had reached by
        then. ``elections`` counts elections started, not won. ``ops`` counts
        client operations by outcome, where ``info`` includes those still
        unanswered. ``committed`` is the highest committed log index.
        """
        timeline = self.timeline
        ops = world.history.ops
        ok = sum(1 for op in ops if op.outcome == OK)
        return {
            "leaders": [list(change) for change in timeline.leaders],
            "elections": timeline.elections,
            "max_term": timeline.max_term,
            "ops": {"ok": ok, "info": len(ops) - ok},
            "committed": timeline.committed,
        }


def build_cluster(world: World, n: int, config: RaftConfig | None = None) -> RaftCluster:
    """Add ``n`` Raft nodes to ``world``, watched by a checker. Call before the world runs."""
    config = config or RaftConfig()
    nodes: dict[int, RaftNode] = {}

    async def main(ctx: Context) -> None:
        # Runs once per incarnation: a restart is a new node on the old disk.
        node = nodes[ctx.id] = RaftNode(ctx, config)
        await node.run()

    for _ in range(n):
        world.add_node(main)
    return RaftCluster(config, nodes, RaftChecker(world), LeaderTimeline(world))
