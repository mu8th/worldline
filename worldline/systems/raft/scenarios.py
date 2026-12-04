"""Raft scenarios: the correct store under chaos, one scenario per planted bug, and a live one.

Every scenario here runs the same system, the Raft-replicated key-value store
of this package, with clients that put, get and compare-and-set a few keys
while the network and the nodes misbehave. Scenarios differ in which planted
bug is switched on, how hostile the run is, and how long it lasts.

A run must satisfy two things:

* The safety properties of Figure 3 of the Raft paper. The
  :class:`~worldline.systems.raft.checks.RaftChecker` watches them while the
  run is in progress and compares the logs once more at the end.
* Linearizability of what the clients saw: one order of all the operations,
  consistent with when each was invoked and answered, must explain every
  result. It is the only check that sees the last two planted bugs, which keep
  every log consistent and mislead only the clients.

A bug scenario is tuned so that exploring seeds from 0 finds its bug within
tens to low hundreds of runs, and tuned honestly: the same settings with the
bug switched off, :meth:`RaftScenario.fixed`, pass. The settings make the
failure likely without making it certain, and nothing depends on a particular
seed.

``raft-live`` is the scenario to step through by hand: a minute of light,
steady traffic with no generated faults and a low message rate, for a person
to break with crashes and partitions of their own choosing.

Importing this module registers every scenario in it.
"""

from __future__ import annotations

import copy
from dataclasses import dataclass, replace
from typing import Any

from worldline.checkers import linearizability
from worldline.disk import DiskConfig
from worldline.faults import CHAOS, FaultProfile
from worldline.rng import Rng
from worldline.scenario import Plan, PlannedOp, Scenario, register
from worldline.world import World

from .bugs import (
    ACK_BEFORE_FSYNC,
    CATALOGUE,
    COMMIT_ANY_TERM,
    NO_DEDUP,
    STALE_READ,
    TRUNCATE_ON_APPEND,
    VOTE_WITHOUT_LOG_CHECK,
    Bug,
)
from .cluster import RaftCluster, build_cluster
from .config import RaftConfig
from .workload import mixed_workload

#: The violation kind of a client history that no order of operations explains.
LINEARIZABILITY = "linearizability"

#: Outcomes of the linearizability check, as a run's summary reports them.
LINEARIZABLE = "ok"
NOT_LINEARIZABLE = "violation"
#: The checker's search budget ran out: nothing was proven either way.
EXHAUSTED = "exhausted"


@dataclass
class RaftRun:
    """What one run keeps for its final checks and its summary."""

    cluster: RaftCluster
    #: :data:`LINEARIZABLE`, :data:`NOT_LINEARIZABLE` or :data:`EXHAUSTED`
    #: once the history has been checked; ``None`` until then, and for good
    #: if the run failed before its end.
    linearizability: str | None = None


class RaftScenario(Scenario):
    """A Raft cluster, clients running a mixed workload, and faults.

    The class attributes are the correct cluster under :data:`CHAOS`. A
    subclass changes the ones its scenario needs.
    """

    nodes = 5
    clients = 3
    duration_us = 3_000_000
    profile = CHAOS
    #: Client operations per run.
    operations = 40
    #: Operations start in this leading share of the run, so that the last
    #: ones can finish before it ends.
    busy_share = 0.75
    #: Timing, and which planted bugs are switched on.
    config = RaftConfig()
    #: The planted bug this scenario demonstrates, or ``None``.
    bug: Bug | None = None

    def workload(self, rng: Rng) -> list[PlannedOp]:
        until_us = int(self.duration_us * self.busy_share)
        return mixed_workload(rng, clients=self.clients, count=self.operations, until_us=until_us)

    def build(self, world: World, plan: Plan) -> RaftRun:
        cluster = build_cluster(world, self.nodes, self.config)
        cluster.add_clients(world, plan.ops, self.clients)
        return RaftRun(cluster)

    def check(self, world: World, run: RaftRun) -> None:
        run.cluster.final_check(world)
        if world.violation is not None:
            return
        result = linearizability.check(world.history.ops)
        if result.exhausted:
            run.linearizability = EXHAUSTED
        elif result.ok:
            run.linearizability = LINEARIZABLE
        else:
            run.linearizability = NOT_LINEARIZABLE
            world.fail(
                LINEARIZABILITY,
                f"no order of the operations on key {result.key} explains what clients saw",
                result.message,
                key=result.key,
                ops=list(result.ops),
            )

    def summarize(self, world: World, run: RaftRun) -> dict[str, Any]:
        """The cluster's summary, and how the linearizability check went."""
        return {**run.cluster.summary(world), "linearizability": run.linearizability}

    def fixed(self) -> RaftScenario:
        """This scenario with its bug switched off: the same settings, run by correct code."""
        twin = copy.copy(self)
        twin.name = f"{self.name}-fixed"
        twin.config = replace(self.config, bugs=frozenset())
        twin.bug = None
        return twin


def _bug_config(bug: str, **timing: Any) -> RaftConfig:
    return RaftConfig(bugs=frozenset({bug}), **timing)


class Correct(RaftScenario):
    name = "raft"
    title = "Raft key-value store under chaos"
    description = (
        "Five Raft nodes replicate a key-value store while three clients put, get and "
        "compare-and-set three keys. Nodes crash and restart, partitions come and go, and "
        "bursts of messages are lost. Election safety, log matching, leader completeness "
        "and state machine safety are checked as the run goes, the logs are compared when "
        "it ends, and the clients' history must be linearizable. No planted bug is "
        "switched on, so every seed should pass."
    )


class AckBeforeFsync(RaftScenario):
    name = "raft-ack-before-fsync"
    title = "Raft bug: replies sent before the disk sync"
    description = (
        "Followers acknowledge entries and grant votes while the state that backs the reply "
        "is still in the page cache. Three nodes, a slow disk, a busy workload and frequent "
        "crashes make a crash inside that window likely: a follower comes back without an "
        "entry the leader already counted as committed, and once the leader is gone too, "
        "the two nodes without the entry elect a leader that lacks it."
    )
    bug = CATALOGUE[ACK_BEFORE_FSYNC]
    nodes = 3
    clients = 4
    operations = 80
    #: A slow disk: the longer the fsync, the wider the window a crash can fall into.
    disk = DiskConfig(fsync_us=(4_000, 16_000))
    #: Crashes only, mostly of followers, which are the nodes that acknowledge.
    profile = FaultProfile(crash_rate=6.0, crash_us=(10_000, 300_000), aim_at_leader=0.3)
    #: Quick elections, so that the nodes without the entry elect one of
    #: themselves before the old leader restarts.
    config = _bug_config(
        ACK_BEFORE_FSYNC, heartbeat_us=30_000, election_timeout_us=(100_000, 200_000)
    )


class CommitAnyTerm(RaftScenario):
    name = "raft-commit-any-term"
    title = "Raft bug: entries of earlier terms committed by counting"
    description = (
        "A leader commits an entry of an earlier term as soon as a majority stores it: the "
        "failure of Figure 8 in the Raft paper. Leaders are cut off from the other nodes "
        "again and again while clients can still reach them, so logs diverge in different "
        "terms. A leader catches followers up one entry per message, so a majority can hold "
        "an old entry before the leader's own no-op reaches them."
    )
    bug = CATALOGUE[COMMIT_ANY_TERM]
    nodes = 3
    clients = 5
    duration_us = 6_000_000
    operations = 80
    profile = FaultProfile(partition_rate=6.0, partition_us=(100_000, 400_000), aim_at_leader=0.9)
    config = _bug_config(COMMIT_ANY_TERM, max_batch=1)


class VoteWithoutLogCheck(RaftScenario):
    name = "raft-vote-without-log-check"
    title = "Raft bug: votes granted without comparing logs"
    description = (
        "Voters skip the election restriction and grant their vote to any candidate of a "
        "new term. A node that missed committed entries while it was down or cut off can "
        "then win an election, and the checker sees a leader without an entry that was "
        "already committed."
    )
    bug = CATALOGUE[VOTE_WITHOUT_LOG_CHECK]
    config = _bug_config(VOTE_WITHOUT_LOG_CHECK)


class TruncateOnAppend(RaftScenario):
    name = "raft-truncate-on-append"
    title = "Raft bug: every AppendEntries truncates the follower's log"
    description = (
        "A follower cuts its log back to the end of every AppendEntries it accepts, even "
        "one older than entries it has already acknowledged. Unequal network delays are "
        "enough: a heartbeat overtaken by the next AppendEntries arrives last and erases "
        "an entry that the follower's acknowledgement helped commit."
    )
    bug = CATALOGUE[TRUNCATE_ON_APPEND]
    config = _bug_config(TRUNCATE_ON_APPEND)


class StaleRead(RaftScenario):
    name = "raft-stale-read"
    title = "Raft bug: reads answered from the leader's local state"
    description = (
        "A node that believes it leads answers reads at once from its own state machine. "
        "Leaders are often cut off from the other nodes while clients can still reach them, "
        "so a deposed leader returns a value that a write through the new leader has "
        "already replaced. The logs stay consistent; only the linearizability check of the "
        "client history sees it."
    )
    bug = CATALOGUE[STALE_READ]
    profile = FaultProfile(
        crash_rate=1.5,
        partition_rate=3.0,
        loss_rate=0.5,
        partition_us=(200_000, 800_000),
        aim_at_leader=0.8,
    )
    config = _bug_config(STALE_READ)


class NoDedup(RaftScenario):
    name = "raft-no-dedup"
    title = "Raft bug: a retried command is applied twice"
    description = (
        "The state machine ignores client serial numbers, so a command that is committed "
        "twice, because its client retried after the reply was lost or the leader changed, "
        "takes effect twice. A repeated compare-and-set answers false although it took "
        "effect. The logs stay consistent; only the linearizability check of the client "
        "history sees it."
    )
    bug = CATALOGUE[NO_DEDUP]
    config = _bug_config(NO_DEDUP)


class Live(RaftScenario):
    name = "raft-live"
    title = "Raft key-value store, live: break it yourself"
    description = (
        "Five nodes and two clients doing about four operations a second for a minute, "
        "with no faults scheduled. Step through it and crash nodes, cut them off or drop "
        "messages by hand, then watch the cluster elect a new leader and the clients "
        "carry on. The final checks run over the whole minute."
    )
    clients = 2
    duration_us = 60_000_000
    profile = FaultProfile()
    operations = 240
    busy_share = 0.97
    config = RaftConfig(
        heartbeat_us=100_000,
        election_timeout_us=(300_000, 600_000),
        client_attempt_us=200_000,
        client_deadline_us=2_000_000,
    )


RAFT = register(Correct())
ACK_BEFORE_FSYNC_SCENARIO = register(AckBeforeFsync())
COMMIT_ANY_TERM_SCENARIO = register(CommitAnyTerm())
VOTE_WITHOUT_LOG_CHECK_SCENARIO = register(VoteWithoutLogCheck())
TRUNCATE_ON_APPEND_SCENARIO = register(TruncateOnAppend())
STALE_READ_SCENARIO = register(StaleRead())
NO_DEDUP_SCENARIO = register(NoDedup())
LIVE = register(Live())

#: Bug id -> the scenario that demonstrates it.
BUG_SCENARIOS: dict[str, RaftScenario] = {
    scenario.bug.id: scenario
    for scenario in (
        ACK_BEFORE_FSYNC_SCENARIO,
        COMMIT_ANY_TERM_SCENARIO,
        VOTE_WITHOUT_LOG_CHECK_SCENARIO,
        TRUNCATE_ON_APPEND_SCENARIO,
        STALE_READ_SCENARIO,
        NO_DEDUP_SCENARIO,
    )
}
