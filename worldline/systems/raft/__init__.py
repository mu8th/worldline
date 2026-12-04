"""A Raft-replicated key-value store: the system WorldLine is demonstrated on.

A handful of nodes keep a replicated log by the algorithm of Ongaro and
Ousterhout, "In Search of an Understandable Consensus Algorithm (Extended
Version)", and apply it to a small key-value state machine. Everything Figure 2
of the paper specifies is implemented: leader election (section 5.2), log
replication (5.3), the election restriction and the rule for committing
entries of earlier terms (5.4), and the client interaction of section 8, with
exactly-once commands and linearizable reads.

Out of scope: cluster membership changes (section 6), log compaction and
snapshots (section 7), pre-vote and leadership transfer. Client sessions never
expire, and a client process is assumed not to crash.

The code is written against :class:`worldline.world.Context` and nothing else,
so the same nodes that run under simulated crashes, partitions and message
loss could be given a real network and a real disk.

=============  ============================================================
``messages``   what crosses the network and what the log stores
``node``       one server: Figure 2 as a loop over an inbox
``kv``         the state machine: put, get and cas, each applied once
``client``     a client that retries until answered and records what it saw
``checks``     the safety properties of Figure 3, checked during the run
``bugs``       six planted bugs and the rules they break
``cluster``    assembling nodes, clients and checker in a world
``config``     timing, and which bugs are switched on
``workload``   a mixed put/get/cas workload drawn from a seed
``scenarios``  the scenarios: the correct store, one per bug, and a live one
=============  ============================================================

Importing :mod:`~worldline.systems.raft.scenarios` registers its scenarios;
importing this package does not.
"""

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
from .checks import (
    ELECTION_SAFETY,
    LEADER_COMPLETENESS,
    LOG_MATCHING,
    STATE_MACHINE_SAFETY,
    RaftChecker,
)
from .client import kv_client
from .cluster import NOBODY, LeaderTimeline, RaftCluster, build_cluster
from .config import RaftConfig
from .kv import CAS, GET, PUT, KvStore
from .node import CANDIDATE, FOLLOWER, LEADER, RaftNode
from .workload import mixed_workload

__all__ = [
    "ACK_BEFORE_FSYNC",
    "CANDIDATE",
    "CAS",
    "CATALOGUE",
    "COMMIT_ANY_TERM",
    "ELECTION_SAFETY",
    "FOLLOWER",
    "GET",
    "LEADER",
    "LEADER_COMPLETENESS",
    "LOG_MATCHING",
    "NOBODY",
    "NO_DEDUP",
    "PUT",
    "STALE_READ",
    "STATE_MACHINE_SAFETY",
    "TRUNCATE_ON_APPEND",
    "VOTE_WITHOUT_LOG_CHECK",
    "Bug",
    "KvStore",
    "LeaderTimeline",
    "RaftChecker",
    "RaftCluster",
    "RaftConfig",
    "RaftNode",
    "build_cluster",
    "kv_client",
    "mixed_workload",
]
