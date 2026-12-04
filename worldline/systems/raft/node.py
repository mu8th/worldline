"""One Raft server: Figure 2 of the paper as a single-threaded actor.

A :class:`RaftNode` is a loop over its inbox. Everything that can happen to it
arrives there as a message: an RPC from a peer, a request from a client, and
its own timeouts, which :meth:`worldline.world.Context.timer` delivers the same
way. Each message is handled to completion before the next is looked at, so the
only place where the outside world can interleave with a handler is the one
``await`` this module contains besides ``recv``: the disk sync in
:meth:`RaftNode.run`.

That loop is also where the durability rule of Figure 2 lives. Handlers never
send anything. They change state, write to the disk's page cache and queue the
messages they want sent; the loop makes the writes durable and only then
releases the messages. A vote or an acknowledgement can therefore never leave
a node before the state that backs it would survive a crash.

State is split the way Figure 2 splits it. ``currentTerm``, ``votedFor`` and
the log are on ``ctx.disk``; everything else is a plain attribute and is lost
in a crash. A restart is nothing more than a new ``RaftNode`` reading the same
disk.

Section and figure numbers in comments refer to Ongaro and Ousterhout, "In
Search of an Understandable Consensus Algorithm (Extended Version)". Lines
marked ``BUG <id>`` are the planted bugs of :mod:`worldline.systems.raft.bugs`.
"""

from __future__ import annotations

import asyncio
from dataclasses import dataclass
from typing import Any

from worldline.world import Context

from .bugs import (
    ACK_BEFORE_FSYNC,
    COMMIT_ANY_TERM,
    STALE_READ,
    TRUNCATE_ON_APPEND,
    VOTE_WITHOUT_LOG_CHECK,
)
from .config import RaftConfig
from .kv import GET, KvStore
from .messages import (
    AppendEntries,
    AppendReply,
    ClientReply,
    ClientRequest,
    Entry,
    RequestVote,
    Vote,
)

FOLLOWER = "follower"
CANDIDATE = "candidate"
LEADER = "leader"

#: Where the persistent state of Figure 2 is kept on a node's disk.
TERM_KEY = "term"
VOTE_KEY = "voted_for"
LOG_NAME = "log"


@dataclass(frozen=True, slots=True)
class ElectionTimeout:
    """Timer payload: no leader was heard from for a whole election timeout."""

    epoch: int


@dataclass(frozen=True, slots=True)
class HeartbeatTick:
    """Timer payload: time for the leader to send AppendEntries again."""

    epoch: int


def node_name(pid: int) -> str:
    """The display name of a node, as the world assigns it: n1 for process 0."""
    return f"n{pid + 1}"


class RaftNode:
    """One incarnation of one server. A restart builds a new one on the same disk."""

    def __init__(self, ctx: Context, config: RaftConfig) -> None:
        self.ctx = ctx
        self.config = config
        self.id = ctx.id
        self._bugs = config.bugs
        self._disk = ctx.disk
        self._majority = len(ctx.nodes) // 2 + 1

        # Persistent state (Figure 2): whatever the disk holds is where this
        # incarnation starts. ``log`` is the disk's own list and is changed
        # only through the disk, which is how the disk knows what is unsynced.
        # Log indices start at 1, as in the paper: entry ``i`` is ``log[i - 1]``.
        self.term: int = self._disk.get(TERM_KEY, 0)
        self.voted_for: int | None = self._disk.get(VOTE_KEY)
        self.log: list[Entry] = self._disk.entries(LOG_NAME)

        # Volatile state on every server.
        self.role = FOLLOWER
        self.leader_id: int | None = None
        self.commit_index = 0
        self.last_applied = 0
        self.kv = KvStore(config.bugs)

        # Volatile state of a candidate: who voted for it in this term, in the
        # order the votes arrived.
        self._votes: list[int] = []

        # Volatile state of a leader. ``match_index`` also has an entry for the
        # leader itself: how much of its own log is on its own disk.
        self.next_index: dict[int, int] = {}
        self.match_index: dict[int, int] = {}
        #: Log index -> the client waiting for that entry to be applied.
        self._pending: dict[int, int] = {}

        self._outbox: list[tuple[int, Any]] = []
        self._timer: asyncio.TimerHandle | None = None
        self._timer_epoch = 0
        self._handlers = {
            RequestVote: self._on_request_vote,
            Vote: self._on_vote,
            AppendEntries: self._on_append_entries,
            AppendReply: self._on_append_reply,
            ClientRequest: self._on_client_request,
            ElectionTimeout: self._on_election_timeout,
            HeartbeatTick: self._on_heartbeat_tick,
        }

    # ── The loop ──────────────────────────────────────────────────────────

    async def run(self) -> None:
        """Handle one message at a time, for as long as the process lives."""
        ctx, disk = self.ctx, self._disk
        self._start()
        while True:
            src, message = await ctx.recv()
            self._handlers[type(message)](src, message)
            if ACK_BEFORE_FSYNC in self._bugs:
                # BUG ack-before-fsync: breaks "updated on stable storage before
                # responding to RPCs" (Figure 2). A crash during the fsync below
                # takes back a vote or an acknowledgement that was already sent.
                self._flush()
            # Figure 2: persistent state reaches stable storage before any
            # reply that depends on it leaves the node.
            if disk.dirty:
                await disk.fsync()
                self._on_synced()
            self._flush()

    def _start(self) -> None:
        ctx = self.ctx
        if ctx.incarnation:
            voted = "nobody" if self.voted_for is None else node_name(self.voted_for)
            ctx.note(
                f"restarted: term {self.term}, voted for {voted}, {_entries(len(self.log))}"
            )
        ctx.role(FOLLOWER, self.term)
        self._arm_election_timer()

    def _send(self, dst: int, message: Any) -> None:
        """Queue a message. :meth:`run` sends it once the disk is in sync."""
        self._outbox.append((dst, message))

    def _flush(self) -> None:
        send = self.ctx.send
        for dst, message in self._outbox:
            send(dst, message)
        self._outbox.clear()

    def _on_synced(self) -> None:
        """A leader counts its own log toward a majority only once it is on disk."""
        if self.role == LEADER:
            self.match_index[self.id] = len(self.log)
            self._advance_commit()

    # ── Timers ────────────────────────────────────────────────────────────

    def _set_timer(self, delay_us: int, payload: type) -> None:
        """Replace this node's one pending timer.

        A follower or a candidate waits for an election timeout and a leader
        for its next heartbeat, never both. A timer that fired just before it
        was replaced is already in the inbox and cannot be taken back; the
        epoch in its payload is how its handler knows to ignore it.
        """
        if self._timer is not None:
            self._timer.cancel()
        self._timer_epoch += 1
        self._timer = self.ctx.timer(delay_us, payload(self._timer_epoch))

    def _arm_election_timer(self) -> None:
        # 5.2: a fresh random timeout every time, so that split votes are rare
        # and do not repeat.
        lo, hi = self.config.election_timeout_us
        self._set_timer(self.ctx.rng.randint(lo, hi), ElectionTimeout)

    # ── Terms and roles ───────────────────────────────────────────────────

    def _enter_term(self, term: int, voted_for: int | None) -> None:
        """Move to a later term. A vote belongs to its term, so it starts over."""
        self.term = term
        self._disk.put(TERM_KEY, term)
        self._record_vote(voted_for)

    def _record_vote(self, voted_for: int | None) -> None:
        self.voted_for = voted_for
        self._disk.put(VOTE_KEY, voted_for)

    def _become_follower(self, term: int, src: int) -> None:
        """Fall back to follower because ``src`` showed a term at least as new (5.1)."""
        was_leader = self.role == LEADER
        if term > self.term:
            self._enter_term(term, None)
        self.role = FOLLOWER
        self.leader_id = None
        self.ctx.role(FOLLOWER, self.term)
        if was_leader:
            self.ctx.note(f"steps down: {node_name(src)} is in term {term}")
            # Whoever leads now will answer these clients, when they ask again.
            self._pending.clear()
            self._arm_election_timer()

    def _become_leader(self) -> None:
        ctx = self.ctx
        self.role = LEADER
        self.leader_id = self.id
        voters = ", ".join(node_name(pid) for pid in self._votes)
        ctx.note(f"wins term {self.term} with votes from {voters}")
        ctx.role(LEADER, self.term)
        self.next_index = dict.fromkeys(ctx.peers, len(self.log) + 1)
        self.match_index = dict.fromkeys(ctx.nodes, 0)
        # Section 8: a new leader does not know which of the entries it holds
        # are committed, and 5.4.2 forbids it to commit entries of earlier
        # terms by counting. A no-op of its own term settles both at once.
        self._disk.append(LOG_NAME, Entry(self.term))
        self._replicate()

    # ── Elections (5.2, 5.4.1) ────────────────────────────────────────────

    def _on_election_timeout(self, _src: int, timeout: ElectionTimeout) -> None:
        if timeout.epoch != self._timer_epoch:
            return
        self._enter_term(self.term + 1, self.id)
        self.role = CANDIDATE
        self.leader_id = None
        self._votes = []
        self.ctx.role(CANDIDATE, self.term)
        self._arm_election_timer()
        last_term = self.log[-1].term if self.log else 0
        request = RequestVote(self.term, len(self.log), last_term)
        for peer in self.ctx.peers:
            self._send(peer, request)
        self._count_vote(self.id)

    def _on_request_vote(self, src: int, request: RequestVote) -> None:
        if request.term > self.term:
            self._become_follower(request.term, src)
        granted = (
            request.term == self.term
            and self.voted_for in (None, src)
            and self._log_is_current(request)
        )
        if granted:
            if self.voted_for is None:
                self._record_vote(src)
                self.ctx.emit("vote", self.id, src, self.term)
                self.ctx.note(f"votes for {node_name(src)} in term {self.term}")
            # 5.2: only a granted vote restarts the timeout. A candidate that
            # cannot win must not keep the others from standing.
            self._arm_election_timer()
        # A repeated request from the candidate already voted for gets the
        # same answer again: the first reply may have been lost.
        self._send(src, Vote(self.term, granted))

    def _log_is_current(self, request: RequestVote) -> bool:
        """Is the candidate's log at least as up-to-date as this one (5.4.1)?"""
        if VOTE_WITHOUT_LOG_CHECK in self._bugs:
            # BUG vote-without-log-check: skips the election restriction of
            # 5.4.1. A candidate that lacks committed entries can now win and
            # overwrite them.
            return True
        last_term = self.log[-1].term if self.log else 0
        return (request.last_log_term, request.last_log_index) >= (last_term, len(self.log))

    def _on_vote(self, src: int, vote: Vote) -> None:
        if vote.term > self.term:
            self._become_follower(vote.term, src)
        elif self.role == CANDIDATE and vote.term == self.term and vote.granted:
            self._count_vote(src)

    def _count_vote(self, voter: int) -> None:
        if voter not in self._votes:
            self._votes.append(voter)
            if len(self._votes) >= self._majority:
                self._become_leader()

    # ── Replication, leader side (5.3, 5.4.2) ─────────────────────────────

    def _on_heartbeat_tick(self, _src: int, tick: HeartbeatTick) -> None:
        if tick.epoch != self._timer_epoch:
            return
        self._replicate()

    def _replicate(self) -> None:
        """Send every follower what it lacks, and restart the heartbeat interval.

        Figure 2 asks for heartbeats during idle periods only: a round that
        carries entries tells the followers just as well that this leader is alive.
        """
        for peer in self.ctx.peers:
            self._send_append(peer)
        self._set_timer(self.config.heartbeat_us, HeartbeatTick)

    def _send_append(self, peer: int) -> None:
        """Send ``peer`` the entries it is believed to lack, or none: a heartbeat."""
        log = self.log
        prev = self.next_index[peer] - 1
        prev_term = log[prev - 1].term if prev else 0
        entries = tuple(log[prev : prev + self.config.max_batch])
        self._send(peer, AppendEntries(self.term, prev, prev_term, entries, self.commit_index))

    def _on_append_reply(self, src: int, reply: AppendReply) -> None:
        if reply.term > self.term:
            self._become_follower(reply.term, src)
            return
        if self.role != LEADER or reply.term != self.term:
            return
        if reply.success:
            # A reply may arrive late or twice, so it can only ever raise
            # what is known about the follower.
            if reply.index > self.match_index[src]:
                self.match_index[src] = reply.index
                self._advance_commit()
            self.next_index[src] = self.match_index[src] + 1
            if self.next_index[src] <= len(self.log):
                self._send_append(src)
            return
        # 5.3: back up to where the follower says its log can match, but never
        # below what it has confirmed. A rejection that would not move nextIndex
        # back is stale: the leader has backed up past it already, or has since
        # learned that the follower matches further.
        backed_up = max(self.match_index[src] + 1, reply.index)
        if backed_up < self.next_index[src]:
            self.next_index[src] = backed_up
            self._send_append(src)

    def _advance_commit(self) -> None:
        """Commit the highest index that a majority stores, if 5.4.2 allows it."""
        stored = sorted(self.match_index.values(), reverse=True)
        index = stored[self._majority - 1]
        if index <= self.commit_index:
            return
        from_this_term = self.log[index - 1].term == self.term
        if COMMIT_ANY_TERM in self._bugs:
            # BUG commit-any-term: breaks 5.4.2. An entry of an earlier term is
            # not safe just because a majority stores it: a node with a later
            # entry at that index can still win an election and overwrite it
            # (Figure 8).
            from_this_term = True
        if from_this_term:
            self._commit(index)

    # ── Replication, follower side (5.3) ──────────────────────────────────

    def _on_append_entries(self, src: int, request: AppendEntries) -> None:
        if request.term < self.term:
            # 5.1: a deposed leader learns the current term from the rejection.
            self._send(src, AppendReply(self.term, False, 0))
            return
        if request.term > self.term or self.role != FOLLOWER:
            self._become_follower(request.term, src)
        self.leader_id = src
        self._arm_election_timer()

        log = self.log
        prev = request.prev_index
        if prev > len(log):
            self._send(src, AppendReply(self.term, False, len(log) + 1))
            return
        if prev and log[prev - 1].term != request.prev_term:
            # 5.3: name the first index of the conflicting term, so the leader
            # steps over that whole term instead of one entry per round trip.
            self._send(src, AppendReply(self.term, False, self._start_of_term_at(prev)))
            return

        self._store(src, prev, request.entries)
        match = prev + len(request.entries)
        if TRUNCATE_ON_APPEND in self._bugs and len(log) > match:
            # BUG truncate-on-append: breaks AppendEntries step 3 of Figure 2,
            # which deletes entries only on a conflict. Treating every request
            # as the whole truth lets a delayed or duplicated older one erase
            # newer entries that were already acknowledged.
            self._truncate(match, f"{node_name(src)}'s AppendEntries ends there")
        if request.leader_commit > self.commit_index:
            # Figure 2, step 5: commit only as far as this request vouches for.
            # Anything this log holds beyond ``match`` may be a leftover that
            # the leader does not have.
            self._commit(min(request.leader_commit, match))
        self._send(src, AppendReply(self.term, True, match))

    def _start_of_term_at(self, index: int) -> int:
        """The first index of the run of same-term entries that ``index`` is in."""
        log = self.log
        term = log[index - 1].term
        while index > 1 and log[index - 2].term == term:
            index -= 1
        return index

    def _store(self, src: int, prev: int, entries: tuple[Entry, ...]) -> None:
        """Make the log hold ``entries`` right after index ``prev`` (Figure 2, steps 3 and 4)."""
        log = self.log
        index = prev
        for entry in entries:
            index += 1
            if index <= len(log):
                if log[index - 1].term == entry.term:
                    continue  # already stored: this request overlaps an earlier one
                # 5.3: same index, different term. The existing entry and all
                # after it never were, and never will be, in the leader's log.
                self._truncate(
                    index - 1,
                    f"index {index} conflicts with {node_name(src)}'s entry of term {entry.term}",
                )
            self._disk.append(LOG_NAME, entry)

    def _truncate(self, length: int, why: str) -> None:
        self.ctx.note(f"truncates its log from {len(self.log)} to {_entries(length)}: {why}")
        self._disk.truncate(LOG_NAME, length)

    # ── Commit and apply ──────────────────────────────────────────────────

    def _commit(self, index: int) -> None:
        if index <= self.commit_index:
            return
        self.commit_index = index
        self.ctx.emit("commit", self.id, index, self.log[index - 1].term)
        log = self.log
        while self.last_applied < index:
            self.last_applied += 1
            command = log[self.last_applied - 1].command
            if command is None:
                continue  # a new leader's no-op
            result = self.kv.apply(command)
            client = self._pending.pop(self.last_applied, None)
            if client is not None:
                self._send(client, ClientReply(command.seq, True, result))

    # ── Clients (section 8) ───────────────────────────────────────────────

    def _on_client_request(self, src: int, request: ClientRequest) -> None:
        if self.role != LEADER:
            self._send(src, ClientReply(request.seq, False, leader_hint=self.leader_id))
            return
        if request.kind == GET and STALE_READ in self._bugs:
            # BUG stale-read: breaks the read rule of section 8. Believing to
            # be leader is not the same as being it: a leader cut off from the
            # others answers from a state the cluster has already moved past.
            self._send(src, ClientReply(request.seq, True, self.kv.read(request.key)))
            return
        # Every command, reads included, is answered only after it is applied
        # from the log. A deposed leader cannot commit, so it cannot answer.
        self._disk.append(LOG_NAME, Entry(self.term, request))
        self._pending[len(self.log)] = src
        self._replicate()


def _entries(count: int) -> str:
    return "1 log entry" if count == 1 else f"{count} log entries"
