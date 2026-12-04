"""Deliberately planted bugs, and what each one breaks.

A testing framework is only convincing if it finds real bugs, so this Raft
implementation carries six of them behind switches. Each is a small mistake of
the kind that survives code review and ordinary tests: one branch in the wrong
place, at a spot marked ``BUG <id>`` in the code. With no bug enabled the
implementation is correct.

Enable bugs through :attr:`~worldline.systems.raft.config.RaftConfig.bugs`::

    RaftConfig(bugs=frozenset({STALE_READ}))

:data:`CATALOGUE` describes every bug for a person: the rule it breaks (with
the section of the Raft paper that states the rule), how the failure unfolds as
a sequence of events, and the fix. The node names in the stories are examples;
a real failing run names its own.

The first four bugs break one of the safety properties of Figure 3 and are
caught while the run is in progress by
:class:`~worldline.systems.raft.checks.RaftChecker`. The last two leave every
log consistent and are visible only in what clients were told, so it takes a
linearizability check of the client history to see them.
"""

from __future__ import annotations

from dataclasses import dataclass

ACK_BEFORE_FSYNC = "ack-before-fsync"
COMMIT_ANY_TERM = "commit-any-term"
VOTE_WITHOUT_LOG_CHECK = "vote-without-log-check"
TRUNCATE_ON_APPEND = "truncate-on-append"
STALE_READ = "stale-read"
NO_DEDUP = "no-dedup"


@dataclass(frozen=True)
class Bug:
    """One planted bug, described for a person."""

    id: str
    #: One line naming the mistake.
    title: str
    #: The rule that is broken, with the section of the paper that states it.
    rule: str
    #: How it goes wrong, one event per item, in order.
    story: tuple[str, ...]
    #: What the correct code does instead.
    fix: str


_BUGS = (
    Bug(
        id=ACK_BEFORE_FSYNC,
        title="Replies are sent before the disk sync",
        rule=(
            "Figure 2: currentTerm, votedFor and the log are updated on stable storage "
            "before responding to RPCs."
        ),
        story=(
            "n1 leads term 3 of a three-node cluster while n3 is down, so n1 and n2 are a "
            "majority.",
            "n2 receives entry 8 and acknowledges it while the entry is still in its page "
            "cache. n1 counts the acknowledgement and commits entry 8.",
            "n2 crashes before its fsync finishes. Entry 8 never reaches its disk.",
            "n1 crashes. n2 and n3 restart, and neither of them holds entry 8.",
            "n3 wins the next election with n2's vote. The new leader's log ends before "
            "entry 8, so an entry that was committed, and acknowledged to its client, will "
            "be overwritten.",
        ),
        fix=(
            "Sync first, then send. A vote or an acknowledgement may leave the node only "
            "once the state behind it is durable."
        ),
    ),
    Bug(
        id=COMMIT_ANY_TERM,
        title="Entries of earlier terms are committed by counting replicas",
        rule=(
            "Section 5.4.2: a leader commits only entries of its current term by counting "
            "replicas. Entries of earlier terms are committed indirectly, with the first "
            "entry of the current term that follows them."
        ),
        story=(
            "n1 leads term 2 and appends an entry at index 2. It reaches only n2 before n1 "
            "crashes.",
            "n5 wins term 3 without that entry, appends its own entry at index 2 and crashes "
            "before replicating it.",
            "n1 returns, wins term 4 and copies its term 2 entry to n3. The entry is now on "
            "three of five nodes, so n1 commits it.",
            "n1 crashes. n5 wins term 5 with the votes of n3 and n4: their last entry is of "
            "term 2, and n5's is of term 3.",
            "n5 overwrites index 2 on every node. An entry that was committed, and may have "
            "been applied, is gone.",
        ),
        fix=(
            "Advance commitIndex only to an entry of the leader's own term. Everything "
            "before it is then committed with it, by the Log Matching property."
        ),
    ),
    Bug(
        id=VOTE_WITHOUT_LOG_CHECK,
        title="Votes are granted without comparing logs",
        rule=(
            "Section 5.4.1: a voter denies its vote if its own log is more up-to-date than "
            "the candidate's, that is, if its last entry has a later term, or the same term "
            "and a higher index."
        ),
        story=(
            "n4 is cut off from the other nodes and misses several committed entries.",
            "The partition heals. n4 times out first and asks for votes in a new term.",
            "n2 and n3 grant their votes, although their logs hold committed entries that "
            "n4 lacks.",
            "n4 becomes leader and replaces those entries on every follower with its own "
            "shorter log.",
        ),
        fix=(
            "Grant a vote only if the candidate's last log term is higher than the voter's, "
            "or equal with a log at least as long."
        ),
    ),
    Bug(
        id=TRUNCATE_ON_APPEND,
        title="Every AppendEntries truncates the follower's log",
        rule=(
            "Section 5.3 and Figure 2, AppendEntries step 3: a follower deletes an existing "
            "entry, and all that follow it, only if it conflicts with a new one (same index, "
            "different terms)."
        ),
        story=(
            "n1 sends n2 a heartbeat that ends at index 5 and, right after it, an "
            "AppendEntries carrying entry 6.",
            "The network delivers them out of order. n2 stores entry 6 and acknowledges it; "
            "n1 counts that toward a majority and commits entry 6.",
            "The older heartbeat arrives. n2 cuts its log back to index 5, and entry 6 is "
            "gone from it.",
            "n1 crashes. n2 and a lagging n3 elect a leader whose log lacks the committed "
            "entry.",
        ),
        fix=(
            "Skip the entries the log already holds, and truncate only at the first index "
            "where the terms differ."
        ),
    ),
    Bug(
        id=STALE_READ,
        title="A leader answers reads from its local state",
        rule=(
            "Section 8: a leader must make sure it has not been deposed before it answers a "
            "read-only request. This implementation does so by putting every read through "
            "the log."
        ),
        story=(
            "n1 leads term 2 and is cut off from the other nodes. Clients can still reach it.",
            "The others elect n2 in term 3. A client writes x = 2 through n2 and is told the "
            "write succeeded.",
            "Another client asks n1 for x. n1 still believes it is leader and answers 1 from "
            "its own state machine.",
            "A read that began after the write completed returned the value from before it. "
            "The history is not linearizable.",
        ),
        fix=(
            "Append the read to the log and answer when it commits. A deposed leader cannot "
            "commit, so it cannot answer."
        ),
    ),
    Bug(
        id=NO_DEDUP,
        title="A retried command is applied twice",
        rule=(
            "Section 8: every command carries a client id and a serial number. The state "
            "machine keeps the latest serial number it applied for each client, with the "
            "response, and answers a repeat without executing it again."
        ),
        story=(
            "A client sends cas(x, 1, 2). The leader commits and applies it, and x becomes 2.",
            "The reply is lost. The client times out and sends the same command again.",
            "The command is committed a second time. The state machine runs it again, finds "
            "that x is no longer 1, and answers false.",
            "The client is told its cas failed, although it took effect.",
        ),
        fix=(
            "Keep, for each client, the last serial number applied and its result, and "
            "answer a repeat from that table without running the command."
        ),
    ),
)

#: Bug id -> description, in the order a menu should list them.
CATALOGUE: dict[str, Bug] = {bug.id: bug for bug in _BUGS}
