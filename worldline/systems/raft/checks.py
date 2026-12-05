"""The safety properties of Raft, checked while a run is in progress.

Figure 3 of the Raft paper lists what must hold at every moment of every
execution. :class:`RaftChecker` watches a cluster for four of them:

``election-safety``
    At most one leader per term.
``log-matching``
    If two logs hold an entry with the same index and term, the logs are
    identical up to that index.
``leader-completeness``
    An entry committed in some term is in the log of the leader of every later
    term.
``state-machine-safety``
    No two nodes commit different entries at the same index.

(The fifth, Leader Append-Only, is about a single node's own code and has
nothing to say about what the cluster as a whole did.)

The checker is not part of the system under test and shares no state with it.
It sees what any observer of the run sees: the trace events the nodes emit
(``role``, ``vote``, ``commit``) and the logs on their disks. It looks only
when an event could have broken a property, a new leader or a new commit, so
it costs a run very little.

A violation is reported through ``World.fail`` with a one-line title, a short
account of how the run got there, and evidence that names the nodes, terms,
indices and times involved. Only the first violation of a run is kept: once
one property is broken, the others tend to follow.
"""

from __future__ import annotations

from typing import NamedTuple

from worldline.trace import Event
from worldline.world import World

from .kv import CAS, PUT
from .messages import Entry
from .node import CANDIDATE, LEADER, LOG_NAME

ELECTION_SAFETY = "election-safety"
LOG_MATCHING = "log-matching"
LEADER_COMPLETENESS = "leader-completeness"
STATE_MACHINE_SAFETY = "state-machine-safety"


class _Ballot(NamedTuple):
    """One vote, as the trace showed it."""

    voter: int
    candidate: int
    at_us: int
    #: Which incarnation of the voter cast it: a vote after a restart is the
    #: interesting kind.
    incarnation: int


class _Leader(NamedTuple):
    pid: int
    at_us: int


class _Commit(NamedTuple):
    """The first commit reported for one log index."""

    entry: Entry
    pid: int
    #: The term the committing node was in. Leaders of later terms must hold
    #: the entry; leaders of earlier terms may never have seen it.
    term: int
    at_us: int


class RaftChecker:
    """Online checker for one cluster. Create it once, before the world runs."""

    def __init__(self, world: World) -> None:
        self._world = world
        #: Term -> the node that first announced leadership of it.
        self._leaders: dict[int, _Leader] = {}
        #: Term -> every vote cast in it, in order.
        self._ballots: dict[int, list[_Ballot]] = {}
        #: ``_committed[i - 1]`` is the first commit reported for index ``i``.
        self._committed: list[_Commit] = []
        #: Node -> the commit index its current incarnation last reported.
        self._reported: dict[int, int] = {}
        self._handlers = {
            "role": self._on_role,
            "vote": self._on_vote,
            "commit": self._on_commit,
            "crash": self._on_crash,
        }
        world.observe(self._observe)

    def _observe(self, event: Event) -> None:
        handler = self._handlers.get(event[1])
        if handler is not None:
            handler(event)

    # ── What the checker reads ────────────────────────────────────────────

    def _log(self, pid: int) -> list[Entry]:
        """The log of ``pid`` as that node sees it, or what its disk kept if it is down."""
        proc = self._world.procs[pid]
        if proc.up:
            return proc.disk.entries(LOG_NAME)
        return proc.disk.durable_entries(LOG_NAME)

    def _name(self, pid: int) -> str:
        return self._world.procs[pid].name

    def _command(self, entry: Entry) -> str:
        """What an entry asks for: ``c4's put x=42``, or ``a no-op``."""
        command = entry.command
        if command is None:
            return "a no-op"
        if command.kind == PUT:
            what = f"put {command.key}={command.arg}"
        elif command.kind == CAS:
            what = f"cas {command.key} {command.arg[0]}->{command.arg[1]}"
        else:
            what = f"{command.kind} {command.key}"
        return f"{self._name(command.client_id)}'s {what}"

    def _describe(self, entry: Entry) -> str:
        return f"{self._command(entry)} of term {entry.term}"

    # ── Elections ─────────────────────────────────────────────────────────

    def _on_vote(self, event: Event) -> None:
        at_us, _kind, voter, candidate, term = event
        self._record_ballot(term, voter, candidate, at_us)

    def _on_role(self, event: Event) -> None:
        at_us, _kind, pid, role, term = event
        if role == CANDIDATE:
            # 5.2: a candidate votes for itself. The trace has no vote event
            # for that, but it is a vote like any other.
            self._record_ballot(term, pid, pid, at_us)
        elif role == LEADER:
            self._check_election_safety(pid, term, at_us)
            self._check_leader_completeness(pid, term, at_us)

    def _record_ballot(self, term: int, voter: int, candidate: int, at_us: int) -> None:
        incarnation = self._world.procs[voter].incarnation
        self._ballots.setdefault(term, []).append(_Ballot(voter, candidate, at_us, incarnation))

    def _check_election_safety(self, pid: int, term: int, at_us: int) -> None:
        first = self._leaders.setdefault(term, _Leader(pid, at_us))
        if first.pid == pid:
            return
        a, b = self._name(first.pid), self._name(pid)
        detail = (
            f"{a} announced leadership of term {term} at {_at(first.at_us)}, "
            f"and {b} announced it at {_at(at_us)}. "
        )
        double_votes = self._double_votes(term)
        if double_votes:
            detail += " ".join(self._describe_double_vote(pair) for pair in double_votes)
        else:
            detail += (
                "No node was seen voting for two candidates in that term, so at least one "
                "of the two leads without the votes of a majority."
            )
        self._world.fail(
            ELECTION_SAFETY,
            f"{a} and {b} are both leader in term {term}",
            detail,
            term=term,
            leaders=[first.pid, pid],
            announced_us=[first.at_us, at_us],
            double_votes=[
                {
                    "voter": one.voter,
                    "candidates": [one.candidate, other.candidate],
                    "times_us": [one.at_us, other.at_us],
                }
                for one, other in double_votes
            ],
        )

    def _double_votes(self, term: int) -> list[tuple[_Ballot, _Ballot]]:
        """For every node that voted for two candidates in ``term``: its two ballots."""
        first_ballot: dict[int, _Ballot] = {}
        pairs: dict[int, tuple[_Ballot, _Ballot]] = {}
        for ballot in self._ballots.get(term, ()):
            earlier = first_ballot.setdefault(ballot.voter, ballot)
            if earlier.candidate != ballot.candidate and ballot.voter not in pairs:
                pairs[ballot.voter] = (earlier, ballot)
        return list(pairs.values())

    def _describe_double_vote(self, pair: tuple[_Ballot, _Ballot]) -> str:
        one, other = pair
        restarted = ", after a restart in between" if one.incarnation != other.incarnation else ""
        return (
            f"{self._name(one.voter)} voted for {self._name(one.candidate)} at "
            f"{_at(one.at_us)} and for {self._name(other.candidate)} at "
            f"{_at(other.at_us)}{restarted}."
        )

    def _check_leader_completeness(self, pid: int, term: int, at_us: int) -> None:
        log = self._log(pid)
        for index, commit in enumerate(self._committed, start=1):
            if commit.term >= term:
                continue  # committed in this term or a later one: not this leader's to hold
            held = log[index - 1] if index <= len(log) else None
            if held == commit.entry:
                continue
            leader, committer = self._name(pid), self._name(commit.pid)
            voters = [b.voter for b in self._ballots.get(term, ()) if b.candidate == pid]
            there = (
                f"holds {self._describe(held)} there"
                if held is not None
                else "ends before that index"
            )
            self._world.fail(
                LEADER_COMPLETENESS,
                f"{leader} leads term {term} without the entry {committer} committed "
                f"at index {index}",
                f"{committer} committed {self._describe(commit.entry)} at index {index} "
                f"while in term {commit.term}, at {_at(commit.at_us)}. {leader} won term "
                f"{term} at {_at(at_us)} with a log of {_entries(len(log))} that {there}. "
                f"Its votes came from {', '.join(self._name(v) for v in voters)}.",
                leader=pid,
                term=term,
                index=index,
                entry=self._command(commit.entry),
                entry_term=commit.entry.term,
                committed_by=commit.pid,
                committed_in_term=commit.term,
                committed_us=commit.at_us,
                elected_us=at_us,
                log_length=len(log),
                held_term=None if held is None else held.term,
                voters=voters,
            )
            return

    # ── Commits ───────────────────────────────────────────────────────────

    def _on_crash(self, event: Event) -> None:
        # A restarted node commits its log again from the start, and every
        # entry it commits then is compared again.
        self._reported.pop(event[2], None)

    def _on_commit(self, event: Event) -> None:
        at_us, _kind, pid, index, _term = event
        log = self._log(pid)
        committed = self._committed
        known = len(committed)
        for i in range(self._reported.get(pid, 0) + 1, index + 1):
            entry = log[i - 1]
            if i > len(committed):
                committed.append(_Commit(entry, pid, self._world.roles[pid][1], at_us))
            elif committed[i - 1].entry is not entry and committed[i - 1].entry != entry:
                self._fail_state_machine_safety(i, committed[i - 1], pid, entry, at_us)
                return
        self._reported[pid] = index
        if len(committed) > known:
            self._check_log_matching(pid, index, at_us)

    def _fail_state_machine_safety(
        self, index: int, first: _Commit, pid: int, entry: Entry, at_us: int
    ) -> None:
        a, b = self._name(first.pid), self._name(pid)
        self._world.fail(
            STATE_MACHINE_SAFETY,
            f"{a} and {b} committed different entries at index {index}",
            f"{a} committed {self._describe(first.entry)} at index {index} at "
            f"{_at(first.at_us)}. {b} has now committed {self._describe(entry)} at the same "
            f"index. Their state machines have applied different commands and will not "
            f"agree again.",
            index=index,
            nodes=[first.pid, pid],
            entry_terms=[first.entry.term, entry.term],
            committed_us=[first.at_us, at_us],
        )

    def _check_log_matching(self, pid: int, index: int, at_us: int) -> None:
        """An index was committed for the first time: every log that holds the
        same entry there must agree with the committer's log up to it."""
        log = self._log(pid)
        term = log[index - 1].term
        prefix = log[:index]
        for other in self._world.node_ids:
            theirs = self._log(other)
            if (
                other != pid
                and len(theirs) >= index
                and theirs[index - 1].term == term
                and theirs[:index] != prefix
            ):
                self._fail_log_matching(pid, log, other, theirs, index, f"at {_at(at_us)}")
                return

    def _fail_log_matching(
        self, a: int, log_a: list[Entry], b: int, log_b: list[Entry], index: int, when: str
    ) -> None:
        differ = next(i for i in range(1, index + 1) if log_a[i - 1] != log_b[i - 1])
        term = log_a[index - 1].term
        name_a, name_b = self._name(a), self._name(b)
        self._world.fail(
            LOG_MATCHING,
            f"{name_a} and {name_b} both hold entry {index} of term {term} but differ "
            f"at index {differ}",
            f"Compared {when}: at index {differ}, {name_a} holds "
            f"{self._describe(log_a[differ - 1])} and {name_b} holds "
            f"{self._describe(log_b[differ - 1])}. Both logs go on to hold an entry of "
            f"term {term} at index {index}, and two logs that agree on one entry must "
            f"agree on every entry before it.",
            nodes=[a, b],
            index=index,
            term=term,
            differ_at=differ,
            terms_there=[log_a[differ - 1].term, log_b[differ - 1].term],
        )

    # ── End of run ────────────────────────────────────────────────────────

    def final_check(self) -> None:
        """Compare the logs as the run left them.

        The online checks look at one node at the moment it does something.
        This looks at all of them at rest: Log Matching for every pair of logs
        (a crashed node contributes what its disk kept), and State Machine
        Safety for every running node, whose log must still hold, below its
        commit index, exactly the entries that were first committed there.
        """
        world = self._world
        logs = [(pid, self._log(pid)) for pid in world.node_ids]
        for position, (a, log_a) in enumerate(logs):
            for b, log_b in logs[position + 1 :]:
                shared = _last_shared_index(log_a, log_b)
                if log_a[:shared] != log_b[:shared]:
                    self._fail_log_matching(a, log_a, b, log_b, shared, "at the end of the run")
                    return
        for pid, log in logs:
            for index in range(1, min(self._reported.get(pid, 0), len(log)) + 1):
                first = self._committed[index - 1]
                if log[index - 1] != first.entry:
                    self._fail_state_machine_safety(
                        index, first, pid, log[index - 1], world.now_us
                    )
                    return


def _last_shared_index(log_a: list[Entry], log_b: list[Entry]) -> int:
    """The highest index at which both logs hold an entry of the same term, or 0."""
    for index in range(min(len(log_a), len(log_b)), 0, -1):
        if log_a[index - 1].term == log_b[index - 1].term:
            return index
    return 0


def _entries(count: int) -> str:
    return "1 entry" if count == 1 else f"{count} entries"


def _at(us: int) -> str:
    """A virtual time for a person, exact to the microsecond: ``1204.512 ms``."""
    return f"{us // 1000}.{us % 1000:03d} ms"
